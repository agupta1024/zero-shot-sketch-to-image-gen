import torch
import numpy as np
from torchmetrics.multimodal.clip_score import CLIPScore
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from torchmetrics.image.fid import FrechetInceptionDistance
from skimage.metrics import structural_similarity as ssim
from torchvision import transforms
import matplotlib.pyplot as plt
from transformers import CLIPProcessor, CLIPModel
import cv2
import os
from PIL import Image

NEGATIVE_PROMPT = ("face, eye, person, man, woman, human, skin, "
                   "distorted features, uncanny, blurry background, "
                   "low quality, extra limbs, watermark, text, uncanny")
class AdvancedMetrics:
    def __init__(self, builder, device="cuda"):
        self.device = device
        self.builder = builder
        # 1. LPIPS: Higher = more different, Lower = more similar (perceptually)
        self.lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type='alex').to(device)
        
        # 2. FID: Measures how "real" the images look compared to a distribution
        # Note: FID requires a batch of images to be statistically valid
        self.fid_baseline = FrechetInceptionDistance(feature=2048).to(device)
        self.fid_custom = FrechetInceptionDistance(feature=2048).to(device)
        
        self.clip_baseline = CLIPScore(model_name_or_path="openai/clip-vit-base-patch16").to(device)
        self.clip_custom = CLIPScore(model_name_or_path="openai/clip-vit-base-patch16").to(device)

        self.fid_transform = transforms.Compose([
            transforms.Resize((299, 299)),
            transforms.ToTensor(),
        ])
        self.model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(device)
        self.processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")

    def calculate_metrics(self, generated_image, prompt):
        """
        Calculates the CLIP score between a generated image and the prompt.
        The score is typically between 0 and 100 (higher is better).
        """
        try:
            # 1. Prepare inputs
            inputs = self.processor(text=[prompt], images=generated_image, return_tensors="pt", padding=True).to("cuda")
            
            # 2. Get Features manually to avoid the 'AttributeError'
            with torch.no_grad():
                outputs = self.model(**inputs)
                # This is the hidden tensor the library was looking for!
                image_features = outputs.image_embeds 
                text_features = outputs.text_embeds
            
            # 3. Calculate Cosine Similarity (The CLIP Score)
            # Normalize
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)
            
            # Calculate dot product (logit scale is usually 100 in CLIP)
            logit_scale = self.model.logit_scale.exp()
            score = (image_features @ text_features.T) * logit_scale
            
            return score.item()
            
        except Exception as e:
            print(f"Manual Metrics Error: {e}")
            return 0.0

    def calculate_ssim(self, sketch_pil, generated_pil):
        """Measures structural alignment between sketch and result."""
        # Convert to grayscale and resize to match
        s_np = np.array(sketch_pil.convert("L").resize((256, 256)))
        g_np = np.array(generated_pil.convert("L").resize((256, 256)))
        
        # Extract edges from generated to compare 'lines to lines'
        g_edges = cv2.Canny(g_np, 100, 200)
        
        score, _ = ssim(s_np, g_edges, full=True)
        return score

    def calculate_lpips(self, img_a_pil, img_b_pil):
        """Measures perceptual distance. Lower is better
        LPIPS (Learned Perceptual Image Patch Similarity)
        """
        # LPIPS expects tensors in range [-1, 1]
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])
        t_a = transform(img_a_pil).unsqueeze(0).to(self.device)
        t_b = transform(img_b_pil).unsqueeze(0).to(self.device)
        
        return self.lpips_fn(t_a, t_b).item()

    def add_to_fid(self, pil_image, metric_obj, is_real=True):
        """Standardizes PIL images for FID accumulation."""
        img_t = (self.fid_transform(pil_image) * 255).to(torch.uint8).unsqueeze(0).to(self.device)
        metric_obj.update(img_t, real=is_real)

    def evaluate_model(self, test_dataset, photo_root, num_samples=10):
        """
        Main evaluation loop for unpaired TU-Berlin data.
        photo_root: Path to 'imageresized_ready' to load real distribution.
        """
        detailed_results = []
        scores_baseline_list = []
        scores_custom_list = []
        
        scale_kwargs = {}
        if self.builder.mode == "adapter":
            scale_kwargs["adapter_conditioning_scale"] = 1.5
        else:
            scale_kwargs["controlnet_conditioning_scale"] = 0.7

        # 1. Pre-load Real Distribution for the classes in our test set
        # This fixes the 'real_tensor' issue by using the category pool
        test_labels = list(set([test_dataset[i]["label"] for i in range(len(test_dataset))]))
        print(f"Loading real photo distributions for: {test_labels}")
        
        for label in test_labels:
            class_path = os.path.join(photo_root, label)
            if os.path.exists(class_path):
                for img_name in os.listdir(class_path)[:50]: # 20 photos per class is plenty
                    img_real = Image.open(os.path.join(class_path, img_name)).convert("RGB")
                    self.add_to_fid(img_real, self.fid_baseline, is_real=True)
                    self.add_to_fid(img_real, self.fid_custom, is_real=True)

        # Generation & Sample Metric Loop
        np_indices = np.random.randint(0, len(test_dataset), size=num_samples)
        for i in np_indices:
            data = test_dataset[i]
            # Convert normalized tensor back to PIL
            sketch_pil = transforms.ToPILImage()(data["conditioning_pixel_values"] * 0.5 + 0.5)
            prompt = data["caption"]
            
            with torch.no_grad():
                # --- BASELINE GENERATION ---
                img_base = self.builder.baseline_pipe(
                    prompt, 
                    negative_prompt=NEGATIVE_PROMPT,
                    image=sketch_pil, 
                    num_inference_steps=40,
                    guidance_scale=8.0,
                    **scale_kwargs
                ).images[0]

                # 2. Generate Custom (Your LoRA Model)
                img_custom = self.builder.custom_pipe(
                    prompt,
                    negative_prompt=NEGATIVE_PROMPT,
                    image=sketch_pil,
                    num_inference_steps=40,
                    guidance_scale=8.0,
                    **scale_kwargs,
                ).images[0]
                # img_base = self.builder.baseline_pipe(
                #     prompt, image=sketch_pil, num_inference_steps=80
                # ).images[0]
                # # Generate Custom (Your LoRA Model)
                # img_custom = self.builder.custom_pipe(
                #     prompt,
                #     negative_prompt=NEGATIVE_PROMPT,
                #     image=sketch_pil,
                #     num_inference_steps=80,
                #     **scale_kwargs,
                #     guidance_scale=8.0,
                # ).images[0]

            label = data['label']
            real_photo_pil = Image.open(data['p_path']).convert("RGB")

            # wandb.log({"NIQE_Score": custom_niqe})
            # Calculate LPIPS
            lpips_base = self.calculate_lpips(img_base, real_photo_pil)
            lpips_custom = self.calculate_lpips(img_custom, real_photo_pil)

            # Individual Image Metrics
            ssim_base = self.calculate_ssim(sketch_pil, img_base)
            ssim_custom = self.calculate_ssim(sketch_pil, img_custom)
            
            # Update Batch Metrics
            self.add_to_fid(img_base, self.fid_baseline, is_real=False)
            self.add_to_fid(img_custom, self.fid_custom, is_real=False)

            clip_b = self.calculate_metrics(img_base, prompt)
            clip_c = self.calculate_metrics(img_custom, prompt)
            scores_baseline_list.append(clip_b)
            scores_custom_list.append(clip_c)

            detailed_results.append({
                "label": data["label"],
                "prompt": prompt,
                "images": [sketch_pil, img_base, img_custom],
                "ssim_base": ssim_base,
                "ssim_custom": ssim_custom,
                "clip_base": clip_b,
                "clip_custom": clip_c,
                "lpips_base": lpips_base,
                "lpips_custom": lpips_custom,
            })
            print(f"Sample {i} | {data['label']} | Base SSIM: {ssim_base:.3f} | Cust SSIM: {ssim_custom:.3f}")

        stats = {
            "baseline": {
                "FID": self.fid_baseline.compute().detach().item(),
                "CLIP": np.mean(scores_baseline_list).item(),
                "Mean_SSIM": np.mean([r["ssim_base"] for r in detailed_results]).item(),
                "Mean_LPIPS": np.mean([r["lpips_base"] for r in detailed_results]).item()
            },
            "custom_lora": {
                "FID": self.fid_custom.compute().detach().item(),
                "CLIP": np.mean(scores_custom_list).item(),
                "Mean_SSIM": np.mean([r["ssim_custom"] for r in detailed_results]).item(),
                "Mean_LPIPS": np.mean([r["lpips_custom"] for r in detailed_results]).item(),
            }
        }
        
        return detailed_results, stats

    def save_comparison_grid(self, results, save_path="results_grid.png"):
        num_samples = len(results)
        fig, axes = plt.subplots(num_samples, 3, figsize=(15, 5 * num_samples))
        
        cols = ["Input Sketch", "Baseline (SD 1.5)", "My Model (LoRA)"]
        
        for i, res in enumerate(results):
            for j, img in enumerate(res["images"]):
                ax = axes[i, j] if num_samples > 1 else axes[j]
                ax.imshow(img)
                ax.axis("off")
                
                # Add Titles to the first row
                if i == 0:
                    ax.set_title(cols[j], fontsize=16, fontweight='bold')
                
                # Add Score Label to images
                if j == 0: ax.text(10, 30, f"Prompt: {res['label']}", color="white", backgroundcolor="black")
                if j == 1: ax.text(10, 30, f"CLIP: {res['clip_base']:.2f}", color="white", backgroundcolor="black")
                if j == 2: ax.text(10, 30, f"CLIP: {res['clip_custom']:.2f}", color="white", backgroundcolor="black")

        plt.tight_layout()
        plt.savefig(save_path)
        print(f"Comparison grid saved to {save_path}")
