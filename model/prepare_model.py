from transformers import CLIPTextModel, CLIPTokenizer
from diffusers import AutoencoderKL, UNet2DConditionModel
from diffusers import DDPMScheduler
from peft import get_peft_model
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
from peft import PeftModel
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel

class ModelBuilder:
    def __init__(self, model_params, device, lora_config):
        self.model_parameters = model_params
        self.lora_config = lora_config
        self.device = device
        self.dtype = self.model_parameters['dtype']
        self.build_custom_model()

    def build_custom_model(self):
        # 1. Load Components
        self.tokenizer = CLIPTokenizer.from_pretrained(self.model_parameters['SD_MODEL'], subfolder="tokenizer")
        self.text_encoder = CLIPTextModel.from_pretrained(self.model_parameters['SD_MODEL'], subfolder="text_encoder").to(self.device)
        self.vae = AutoencoderKL.from_pretrained(self.model_parameters['SD_MODEL'], subfolder="vae").to(self.device)
        self.unet = UNet2DConditionModel.from_pretrained(self.model_parameters['SD_MODEL'], subfolder="unet").to(self.device)
        self.noise_scheduler = DDPMScheduler.from_pretrained(self.model_parameters['SD_MODEL'], subfolder="scheduler")
        
        # NOTE: For training, we load ControlNet in float32 for stability
        self.controlnet_base = ControlNetModel.from_pretrained(
            self.model_parameters['CONTROLNET_CHECKPOINT']
        ).to(self.device)

        # 2. Freeze base components
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.unet.requires_grad_(False) # Freeze whole UNet
    
        # 3. Attach LoRA (Only LoRA layers will have requires_grad=True)
        self.unet = get_peft_model(self.unet, self.lora_config)
        
        # 4. UNFREEZE ControlNet for training
        self.controlnet_base.requires_grad_(True)

    def get_trainable_params(self):
        """Helper for your Optimizer to find exactly what to train."""
        # This picks up LoRA layers + all ControlNet layers
        return list(filter(lambda p: p.requires_grad, self.unet.parameters())) + \
               list(self.controlnet_base.parameters())

    def build_custom_pipe(self, load_pretrained=False):
        """
        Assembles a pipeline using the LIVE training objects.
        This ensures WandB validation shows the CURRENT progress.
        """
        self.custom_pipe = StableDiffusionControlNetPipeline(
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            unet=self.unet, # The LoRA-wrapped version
            controlnet=self.controlnet_base,
            scheduler=self.noise_scheduler,
            safety_checker=None,
            feature_extractor=None,
        ).to(self.device)
        
        # UniPC is standard for fast validation/inference
        self.custom_pipe.scheduler = UniPCMultistepScheduler.from_config(self.custom_pipe.scheduler.config)
        return self.custom_pipe
        
    def load_pretrained_pipeline(self, controlnet_path, lora_path):
        print("Loading specialized pipeline...")
        
        # Load the ControlNet
        controlnet = ControlNetModel.from_pretrained(controlnet_path, torch_dtype=self.dtype)
        
        # 2. Load the Base Pipeline
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            self.model_parameters['SD_MODEL'],
            controlnet=controlnet,
            torch_dtype=self.dtype,
            safety_checker=None
        ).to(self.device)

        # Load and Attach the LoRA weights to the UNet
        pipe.unet = PeftModel.from_pretrained(pipe.unet, lora_path)
        
        # Set an efficient scheduler (UniPC is faster than the default for eval)
        pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)
        
        print("Pipeline ready for Zero-Shot Evaluation.")
        return pipe

    def build_baseline_pipe(self):
        # BASELINE: Standard SD 1.5 + Scribble ControlNet
        self.baseline_pipe = StableDiffusionControlNetPipeline.from_pretrained(
            self.model_parameters['SD_MODEL'], 
            controlnet=self.controlnet_base, 
            torch_dtype=self.dtype
        ).to(self.device)

        return self.baseline_pipe