from diffusers import StableDiffusionControlNetPipeline, ControlNetModel, UniPCMultistepScheduler
import torch
from PIL import Image

# 1. Load the "Scribble" ControlNet (This handles your paint strokes)
controlnet = ControlNetModel.from_pretrained(
    "lllyasviel/sd-controlnet-scribble", torch_dtype=torch.float16
)

# 2. Load the Stable Diffusion backbone
pipe = StableDiffusionControlNetPipeline.from_pretrained(
    "runwayml/stable-diffusion-v1-5", controlnet=controlnet, torch_dtype=torch.float16
)

# 3. Use a fast scheduler to reduce compute time (Constraint handling)
pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config)

# 4. Prepare your stroke image (Black and white sketch)
sketch_image = Image.open("mountain_sketch.webp")

# 5. Generate (Zero-shot: Use a text prompt for an UNSEEN class)
prompt = "A photorealistic majestic mountain range at sunset"
image = pipe(prompt, sketch_image, num_inference_steps=20).images[0]
image.save("result.png")