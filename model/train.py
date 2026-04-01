import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import wandb
from torchvision import transforms
from PIL import Image
import numpy as np
NEGATIVE_PROMPT = ("face, eye, person, man, woman, human, skin, "
                   "distorted features, uncanny, blurry background, "
                   "low quality, extra limbs, watermark, text, uncanny")
class ModelTraining:
    def __init__(self, builder, learning_rate=1e-4):
        # We pull the initialized components from your ModelBuilder
        self.builder = builder
        self.device = builder.device
        self.unet = builder.unet.to(self.device).float()
        self.controlnet_adapter = builder.controlnet_adapter.to(self.device).float()
        self.vae = builder.vae.to(self.device).float()
        self.text_encoder = builder.text_encoder.to(self.device).float()
        self.tokenizer = builder.tokenizer
        self.noise_scheduler = builder.noise_scheduler
        self.lr = learning_rate
        self.val_pipe = self.builder.build_custom_pipe(load_adapter=True)
        self.val_pipe.set_progress_bar_config(disable=True)

    def train(self, train_dataset, val_dataset, batch_size=1, load_adapter=True, num_epochs=10):
        scale_kwargs = {}
        if load_adapter:
            scale_kwargs["adapter_conditioning_scale"] = 0.7
        else:
            scale_kwargs["controlnet_conditioning_scale"] = 0.7

        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        trainable_params = self.builder.get_trainable_params()
        optimizer = torch.optim.AdamW(trainable_params, lr=self.lr)
        num_training_steps = len(train_dataloader) * num_epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 
            T_max=num_training_steps, 
            eta_min=1e-6 # The lowest the LR will go
        )
        for epoch in range(num_epochs):
            self.unet.train()
            self.controlnet_adapter.train()
            progress_bar = tqdm(total=len(train_dataloader))
            progress_bar.set_description(f"Epoch {epoch}")
            
            for batch in train_dataloader:
                # 1. Get Latents (Photo -> Latent Space)
                # Ensure photo is moved to device
                pixel_values = batch["pixel_values"].to(self.device)
                latents = self.vae.encode(pixel_values).latent_dist.sample()
                latents = latents * 0.18215

                # 2. Add Noise (The Diffusion Process)
                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0, self.noise_scheduler.config.num_train_timesteps, 
                    (latents.shape[0],), device=self.device
                ).long()
                noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

                # 3. Get Text Embeddings
                inputs = self.tokenizer(
                    batch["caption"], padding="max_length", 
                    max_length=self.tokenizer.model_max_length, 
                    truncation=True, return_tensors="pt"
                ).input_ids.to(self.device)
                encoder_hidden_states = self.text_encoder(inputs)[0].to(self.device)

                # 4. Get Sketch Hints from ControlNet
                # conditioning_pixel_values = the sketch image
                sketch = batch["conditioning_pixel_values"].to(self.device)
                
                if not load_adapter:
                    controlnet_adapter_state, mid_block_res_sample = self.controlnet_adapter(
                        noisy_latents.to(self.device),
                        timesteps.to(self.device),
                        encoder_hidden_states=encoder_hidden_states.to(self.device),
                        controlnet_cond=sketch.to(self.device),
                        return_dict=False,
                    )
                else:
                    controlnet_adapter_state = self.controlnet_adapter(sketch)
                    mid_block_res_sample = None

                # U-Net Predicts Noise using Text + Sketch Hints
                model_pred = self.unet(
                    noisy_latents.to(self.device),
                    timesteps.to(self.device),
                    encoder_hidden_states=encoder_hidden_states.to(self.device),
                    down_block_additional_residuals=controlnet_adapter_state,
                    mid_block_additional_residual=mid_block_res_sample,
                ).sample

                # 6. Loss & Optimization
                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                loss.backward()
                # Logging gradient norms for trainable parameters (LoRA + ControlNet)
                total_norm = 0.0
                for p in trainable_params:
                    if p.grad is not None:
                        param_norm = p.grad.detach().data.norm(2)
                        total_norm += param_norm.item() ** 2
                total_norm = total_norm ** 0.5

                torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
                wandb.log({
                    "train_loss": loss.item(),
                    "gradient_global_norm": total_norm,
                    "learning_rate": scheduler.get_last_lr()[0]
                })

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                progress_bar.update(1)
                progress_bar.set_postfix(loss=loss.item())

            # --- VALIDATION LOGGING (Every 5 Epochs) ---
            if epoch % 5 == 0:
                self.unet.eval()
                self.controlnet_adapter.eval()
                self.val_pipe.unet = self.unet
                if load_adapter:
                    self.val_pipe.adapter = self.controlnet_adapter
                else:
                    self.val_pipe.controlnet = self.controlnet_adapter
                val_images = []
                np_indices = np.random.randint(0, len(val_dataset), size=3)
                for i in np_indices:
                # Pick 3 specific sketches from your test/val set to track
                    val_data = val_dataset[i]
                    sketch_pil = transforms.ToPILImage()(val_data["conditioning_pixel_values"] * 0.5 + 0.5)
                    
                    with torch.no_grad():
                        # Use your CUSTOM pipe (LoRA + ControlNet)
                        generated = self.val_pipe(val_data["caption"],
                                                  negative_prompt=NEGATIVE_PROMPT,
                                                  image=sketch_pil,
                                                  num_inference_steps=40,
                                                  **scale_kwargs,
                                                  guidance_scale=8.0,
                                                  ).images[0]
                    
                    # Create a combined image (Sketch vs Result)
                    combined = Image.new('RGB', (256*2, 256))
                    combined.paste(sketch_pil.resize((256, 256)), (0, 0))
                    combined.paste(generated.resize((256, 256)), (256, 0))
                    
                    val_images.append(wandb.Image(combined, caption=f"Epoch {epoch}: {val_data['label']}"))
                
                    # Log images to WandB
                    wandb.log({"visual_evolution": val_images}, step=epoch)

            # 7. Save weights for Inference (disabled to save disk space)
            # self.unet.save_pretrained(f"./checkpoints/lora-epoch-{epoch}")
            # self.controlnet.save_pretrained(f"./checkpoints/controlnet-epoch-{epoch}")
        self.unet.save_pretrained("./lora-sketch-model")
        self.controlnet_adapter.save_pretrained("./controlnet_adapter-sketch-model")