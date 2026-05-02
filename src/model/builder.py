"""Model assembly utilities for SD, Adapter/ControlNet, and LoRA pipelines."""

import os
import subprocess
from pathlib import Path
import torch
from diffusers import (
    AutoencoderKL,
    ControlNetModel,
    DDPMScheduler,
    DPMSolverMultistepScheduler,
    StableDiffusionAdapterPipeline,
    StableDiffusionControlNetPipeline,
    StableDiffusionPipeline,
    T2IAdapter,
    UNet2DConditionModel,
)
from peft import get_peft_model
from transformers import CLIPTextModel, CLIPTokenizer

def fix_git_lfs():
    """Forces git lfs to pull the heavy weights locally during runtime."""
    print("Attempting to pull Git LFS weights via Python...")
    try:
        # Initialize LFS
        subprocess.run(["git", "lfs", "install"], check=True)
        # Pull the actual files to replace the tiny text pointers
        subprocess.run(["git", "lfs", "pull"], check=True)
        print("Git LFS pull successful!")
    except subprocess.CalledProcessError as e:
        print(f"Warning: Git LFS command failed. Error: {e}")

class ModelBuilder:  # pylint: disable=too-many-instance-attributes
    """Builds training/evaluation models and generation pipelines."""

    def __init__(
        self,
        model_params,
        device,
        lora_config,
        load_pretrained=False,
        load_adapter=True,
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self.model_parameters = model_params
        self.lora_config = lora_config
        self.device = device
        self.mode = "adapter" if load_adapter else "controlnet"
        self.dtype = self.model_parameters["dtype"]

        self.base_param_count = 0
        self.tokenizer = None
        self.text_encoder = None
        self.vae = None
        self.unet = None
        self.noise_scheduler = None
        self.controlnet_adapter = None
        self.custom_pipe = None
        self.baseline_pipe = None

        if os.getenv('GITHUB_ACTIONS') == 'true':
            fix_git_lfs()
        self.build_custom_model(load_adapter=load_adapter)
        self.build_baseline_pipe()
        self.build_custom_pipe(
            load_pretrained=load_pretrained,
            load_adapter=load_adapter,
        )

    def build_custom_model(self, load_adapter=True):
        """Load core modules, apply LoRA, and prepare trainable components."""
        self.tokenizer = CLIPTokenizer.from_pretrained(
            self.model_parameters["SD_MODEL"],
            subfolder="tokenizer",
        )
        self.text_encoder = CLIPTextModel.from_pretrained(
            self.model_parameters["SD_MODEL"],
            subfolder="text_encoder",
            low_cpu_mem_usage=True,
            device_map=None,
        ).to(self.device)
        self.vae = AutoencoderKL.from_pretrained(
            "stabilityai/sd-vae-ft-mse",
            torch_dtype=torch.float32,
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.unet = UNet2DConditionModel.from_pretrained(
            self.model_parameters["SD_MODEL"],
            subfolder="unet",
            low_cpu_mem_usage=True,
        ).to(self.device)
        self.noise_scheduler = DDPMScheduler.from_pretrained(
            self.model_parameters["SD_MODEL"],
            subfolder="scheduler",
        )

        if not load_adapter:
            self.controlnet_adapter = ControlNetModel.from_pretrained(
                self.model_parameters["CONTROLNET_CHECKPOINT"],
            ).to(self.device)
        else:
            print("************* Loading Adapter for Training... *************")
            self.controlnet_adapter = T2IAdapter.from_pretrained(
                self.model_parameters["ADAPTER_CHECKPOINT"],
                weight_name="diffusion_pytorch_model.bin",
                torch_dtype=self.dtype,
                use_safetensors=False,
            ).to(self.device)

        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.unet.requires_grad_(False)
        self.set_base_parameter_count()

        self.unet = get_peft_model(self.unet, self.lora_config)
        if os.getenv('GITHUB_ACTIONS') == 'true':
            self.controlnet_adapter.requires_grad_(False)
        else:
            self.controlnet_adapter.requires_grad_(True)
        self.controlnet_adapter.to(self.dtype)

    def set_base_parameter_count(self):
        """Compute total parameter count for reporting purposes."""
        self.base_param_count = (
            sum(p.numel() for p in self.unet.parameters())
            + sum(p.numel() for p in self.controlnet_adapter.parameters())
        )

    def get_trainable_params(self):
        """Return all trainable params (LoRA in UNet + adapter/controlnet)."""
        unet_trainable = [p for p in self.unet.parameters() if p.requires_grad]
        return unet_trainable + list(self.controlnet_adapter.parameters())

    def print_trainable_parameters(self):
        """Print a short training-parameter summary."""
        trainable_params = sum(
            p.numel() for p in self.get_trainable_params() if p.requires_grad
        )
        for name, param in self.unet.named_parameters():
            if "lora" in name and param.requires_grad:
                print(f"Detected Trainable LoRA: {name} | Shape: {list(param.shape)}")
                break

        print("--- TRAINING STATS ---")
        print(f"Trainable Params: {trainable_params:,d}")
        print(f"Total Params: {self.base_param_count:,d}")
        print(f"Training %: {100 * trainable_params / self.base_param_count:.2f}%")

    def build_custom_pipe(self, load_adapter=True, load_pretrained=False):
        """Assemble custom pipeline from live training modules."""
        tmp_pipe = StableDiffusionPipeline.from_pretrained(
            self.model_parameters["SD_MODEL"],
            vae=self.vae,
            text_encoder=self.text_encoder,
            tokenizer=self.tokenizer,
            unet=self.unet,
            scheduler=self.noise_scheduler,
            safety_checker=None,
            feature_extractor=None,
        )

        if load_pretrained:
            self.custom_pipe = self.load_pretrained_pipeline(
                controlnet_path=self.model_parameters["SAVED_CONTROLNET"],
                adapter_path=self.model_parameters["SAVED_ADAPTER"],
                lora_path=self.model_parameters["SAVED_LORA"],
                pipe=tmp_pipe,
                load_adapter=load_adapter,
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
            algorithm_type="sde-dpmsolver++",
        )
        return self.custom_pipe.to(self.device)

    def load_pretrained_pipeline(
        self,
        controlnet_path,
        adapter_path,
        lora_path,
        pipe,
        load_adapter=True,
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments
        """Load saved adapter/controlnet and LoRA weights into a pipeline."""
        print("Loading specialized pipeline...")

        if not load_adapter:
            controlnet = ControlNetModel.from_pretrained(
                controlnet_path,
                torch_dtype=self.dtype,
            )
            pipe = StableDiffusionControlNetPipeline.from_pipe(
                pipe,
                controlnet=controlnet,
                torch_dtype=self.dtype,
            )
        else:
            print(f" ********* Loading adapter from {Path(adapter_path).resolve()}...")
            adapter = T2IAdapter.from_pretrained(
                adapter_path,
                torch_dtype=self.dtype,
            )
            print(f" ********* Loading adapter from {adapter_path}...")
            pipe = StableDiffusionAdapterPipeline.from_pipe(
                pipe,
                adapter=adapter,
                torch_dtype=self.dtype,
            )

        pipe.unet.load_adapter(lora_path, adapter_name="default")
        pipe.unet.set_adapter("default")
        pipe.scheduler = DPMSolverMultistepScheduler.from_config(
            pipe.scheduler.config,
            use_karras_sigmas=True,
            algorithm_type="sde-dpmsolver++",
        )

        print("Pipeline ready for Zero-Shot Evaluation.")
        return pipe.to(self.device)

    def build_baseline_pipe(self, load_adapter=True):
        """Build baseline SD pipeline with either adapter or controlnet."""
        if load_adapter:
            self.baseline_pipe = StableDiffusionAdapterPipeline.from_pretrained(
                self.model_parameters["SD_MODEL"],
                adapter=T2IAdapter.from_pretrained(
                    self.model_parameters["ADAPTER_CHECKPOINT"],
                    torch_dtype=self.dtype,
                ),
                torch_dtype=self.dtype,
            ).to(self.device)
        else:
            self.baseline_pipe = StableDiffusionControlNetPipeline.from_pretrained(
                self.model_parameters["SD_MODEL"],
                controlnet=ControlNetModel.from_pretrained(
                    self.model_parameters["CONTROLNET_CHECKPOINT"],
                ),
                torch_dtype=self.dtype,
            ).to(self.device)

        return self.baseline_pipe
