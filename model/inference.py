from diffusers import StableDiffusionControlNetPipeline, ControlNetModel
import torch
from PIL import Image

class GenerateImages:
    def __init__(self, custom_pipe, baseline_pipe):
        self.custom_pipe = custom_pipe
        self.baseline_pipe = baseline_pipe
        pass

    def inference(self, pipe, sketch_path, unseen_prompt):
        sketch = Image.open(sketch_path).convert("RGB")
        # Generate Baseline Image
        baseline_image = pipe(
            prompt=unseen_prompt, 
            image=sketch, 
            num_inference_steps=20, 
            controlnet_conditioning_scale=1.0 # Standard strength
        ).images[0]

        baseline_image.save("./results/baseline_result.png")
        # baseline_image = self.baseline_pipe(prompt="A modern chair", image=sketch).images[0]
        # Load YOUR Custom LoRA weights into the pipe
        pipe.unet.load_adapter("./lora-sketch-model")

        # Run Inference
        image = pipe(
            prompt=unseen_prompt, 
            image=sketch, 
            num_inference_steps=20,
            controlnet_conditioning_scale=0.8
        ).images[0]
        image.save("./results/custom_pipe_result.png")
        return baseline_image, image