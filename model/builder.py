from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import AutoencoderKL, UNet2DConditionModel
from diffusers import DDPMScheduler
from peft import get_peft_model
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
from diffusers import T2IAdapter, StableDiffusionAdapterPipeline
from diffusers import StableDiffusionPipeline
from peft import PeftModel
import torch
from diffusers import DPMSolverMultistepScheduler

class ModelBuilder:
    def __init__(self, model_params, device, lora_config, load_pretrained=False, load_adapter=True):
        self.model_parameters = model_params
        self.lora_config = lora_config
        self.device = device
        self.mode = "adapter" if load_adapter else "controlnet"
        self.dtype = self.model_parameters['dtype']
        self.build_custom_model(load_adapter=load_adapter)
        self.build_baseline_pipe()
        self.build_custom_pipe(load_pretrained=load_pretrained, load_adapter=load_adapter)

    def build_custom_model(self, load_adapter=True):
        # 1. Load Components
        self.tokenizer = CLIPTokenizer.from_pretrained(self.model_parameters['SD_MODEL'], subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(self.model_parameters['SD_MODEL'], subfolder="text_encoder",
                                                            low_cpu_mem_usage=True, device_map=None).to(self.device)
        # self.vae = AutoencoderKL.from_pretrained(self.model_parameters['SD_MODEL'], subfolder="vae").to(self.device)
        self.vae = AutoencoderKL.from_pretrained(
            "stabilityai/sd-vae-ft-mse", 
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.unet = UNet2DConditionModel.from_pretrained(self.model_parameters['SD_MODEL'], subfolder="unet",
                                                         low_cpu_mem_usage=True,).to(self.device)
        self.noise_scheduler = DDPMScheduler.from_pretrained(self.model_parameters['SD_MODEL'], subfolder="scheduler")
        
        if not load_adapter:
            self.controlnet_adapter = ControlNetModel.from_pretrained(
                self.model_parameters['CONTROLNET_CHECKPOINT']
            ).to(self.device)
        else:
            self.controlnet_adapter = T2IAdapter.from_pretrained(self.model_parameters['ADAPTER_CHECKPOINT'],
                                                          torch_dtype=self.dtype,
                                                          use_safetensors=False).to(self.device)
        # Freeze base components
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.unet.requires_grad_(False)

        self.set_base_parameter_count()
    
        # Attach LoRA (Only LoRA layers will have requires_grad=True)
        self.unet = get_peft_model(self.unet, self.lora_config)
        
        # UNFREEZE ControlNet/ Adapter for training
        self.controlnet_adapter.requires_grad_(True)
        self.controlnet_adapter.to(self.dtype)

    def set_base_parameter_count(self):
        self.base_param_count = sum(p.numel() for p in self.unet.parameters()) + \
                                sum(p.numel() for p in self.controlnet_adapter.parameters())

    def get_trainable_params(self):
        """Helper for your Optimizer to find exactly what to train."""
        # This picks up LoRA layers + all ControlNet layers
        return list(filter(lambda p: p.requires_grad, self.unet.parameters())) + \
               list(self.controlnet_adapter.parameters())
    
    def print_trainable_parameters(self):
        trainable_params = sum(p.numel() for p in self.get_trainable_params() if p.requires_grad)       
        for name, param in self.unet.named_parameters():
            if "lora" in name and param.requires_grad:
                print(f"Detected Trainable LoRA: {name} | Shape: {list(param.shape)}")
                break

        print(f"--- TRAINING STATS ---")
        print(f"Trainable Params: {trainable_params:,d}")
        print(f"Total Params: {self.base_param_count:,d}")
        print(f"Training %: {100 * trainable_params / self.base_param_count:.2f}%")

    def build_custom_pipe(self, load_adapter = True, load_pretrained=False):
        """
        Assembles a pipeline using the LIVE training objects.
        This ensures WandB validation shows the CURRENT progress.
        """
        tmp_pipe = StableDiffusionPipeline.from_pretrained(
                self.model_parameters['SD_MODEL'],
                vae=self.vae,
                text_encoder=self.text_encoder,
                tokenizer=self.tokenizer,
                unet=self.unet, # The LoRA-wrapped version
                scheduler=self.noise_scheduler,
                safety_checker=None,
                feature_extractor=None,
            )
        if load_pretrained:
            self.custom_pipe = self.load_pretrained_pipeline(
                self.model_parameters['SAVED_CONTROLNET'], 
                self.model_parameters['SAVED_ADAPTER'],
                self.model_parameters['SAVED_LORA'],
                tmp_pipe,
                load_adapter=load_adapter
            )
            return self.custom_pipe

        if not load_adapter:
            self.custom_pipe = StableDiffusionControlNetPipeline.from_pipe(
                tmp_pipe,
                controlnet=self.controlnet_adapter,
            )
        else:
            self.custom_pipe = StableDiffusionAdapterPipeline.from_pipe(
                tmp_pipe,
                adapter=self.controlnet_adapter,
            )

        self.custom_pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                                            self.custom_pipe.scheduler.config, 
                                            use_karras_sigmas=True,
                                            algorithm_type="sde-dpmsolver++"
                                        )
        return self.custom_pipe.to(self.device)
        
    def load_pretrained_pipeline(self, controlnet_path, adapter_path, lora_path, pipe, load_adapter=True):
        print("Loading specialized pipeline...")
        
        if not load_adapter:
            # Load the ControlNet
            controlnet = ControlNetModel.from_pretrained(controlnet_path, torch_dtype=self.dtype)
            pipe = StableDiffusionControlNetPipeline.from_pipe(
                pipe,
                controlnet=controlnet,
                torch_dtype=self.dtype
            )
        else:
            # Load the Adapter
            adapter = T2IAdapter.from_pretrained(adapter_path, torch_dtype=self.dtype)
            pipe = StableDiffusionAdapterPipeline.from_pipe(
                pipe,
                adapter=adapter,
                torch_dtype=self.dtype
            )    

        # Load and Attach the LoRA weights to the UNet
        pipe.unet.load_adapter(lora_path, adapter_name="default")
        pipe.unet.set_adapter("default")
        # pipe.load_lora_weights(lora_path)
        # pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
                                            pipe.scheduler.config, 
                                            use_karras_sigmas=True,
                                            algorithm_type="sde-dpmsolver++"
                                        )

        print("Pipeline ready for Zero-Shot Evaluation.")
        return pipe.to(self.device)

    def build_baseline_pipe(self, load_adapter=True):
        # BASELINE: Standard SD 1.5 + Scribble ControlNet
        if load_adapter:
            self.baseline_pipe = StableDiffusionAdapterPipeline.from_pretrained(
                self.model_parameters['SD_MODEL'],
                adapter=T2IAdapter.from_pretrained(self.model_parameters['ADAPTER_CHECKPOINT'], torch_dtype=self.dtype),
                torch_dtype=self.dtype,
            ).to(self.device)
        else:
            self.baseline_pipe = StableDiffusionControlNetPipeline.from_pretrained(
                self.model_parameters['SD_MODEL'],
                controlnet=ControlNetModel.from_pretrained(self.model_parameters['CONTROLNET_CHECKPOINT']),
                torch_dtype=self.dtype
            ).to(self.device)

        return self.baseline_pipe