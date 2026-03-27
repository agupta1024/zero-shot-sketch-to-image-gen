from numpy import rint
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
import wandb
from torchvision import transforms
from PIL import Image

class ModelTraining:
    def __init__(self, builder, learning_rate=1e-4):
        # We pull the initialized components from your ModelBuilder
        self.builder = builder
        self.device = builder.device
        self.unet = builder.unet.to(self.device).float()
        self.controlnet = builder.controlnet_base.to(self.device).float()
        self.vae = builder.vae.to(self.device).float()
        self.text_encoder = builder.text_encoder.to(self.device).float()
        self.tokenizer = builder.tokenizer
        self.noise_scheduler = builder.noise_scheduler
        self.lr = learning_rate
        self.val_pipe = self.builder.build_custom_pipe()
        self.val_pipe.set_progress_bar_config(disable=True)

    def train(self, train_dataset, val_dataset, batch_size=1, num_epochs=10):
        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
        
        # IMPORTANT: Optimizer must track both U-Net (LoRA) and ControlNet parameters
        trainable_params = self.builder.get_trainable_params()
        optimizer = torch.optim.AdamW(trainable_params, lr=self.lr)

        # Ensure models are in training mode

        print(f"Before Train UNet Memory Address: {hex(id(self.unet))}")
        for epoch in range(num_epochs):
            self.unet.train()
            self.controlnet.train()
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
                
                down_block_res_samples, mid_block_res_sample = self.controlnet(
                    noisy_latents.to(self.device),
                    timesteps.to(self.device),
                    encoder_hidden_states=encoder_hidden_states.to(self.device),
                    controlnet_cond=sketch.to(self.device),
                    return_dict=False,
                )

                # 5. U-Net Predicts Noise using Text + Sketch Hints
                model_pred = self.unet(
                    noisy_latents.to(self.device),
                    timesteps.to(self.device),
                    encoder_hidden_states=encoder_hidden_states.to(self.device),
                    down_block_additional_residuals=down_block_res_samples,
                    mid_block_additional_residual=mid_block_res_sample,
                ).sample

                # 6. Loss & Optimization
                loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
                loss.backward()
                wandb.log({"train_loss": loss.item()})

                optimizer.step()
                optimizer.zero_grad()
                
                progress_bar.update(1)
                progress_bar.set_postfix(loss=loss.item())

            # --- VALIDATION LOGGING (Every 5 Epochs) ---
            if epoch % 5 == 0:
                self.unet.eval()
                self.controlnet.eval()
                val_images = []
                print(f"During Validation UNet Memory Address: {hex(id(self.unet))}")
                # Pick 3 specific sketches from your test/val set to track
                for i in range(3):
                    val_data = val_dataset[i]
                    sketch_pil = transforms.ToPILImage()(val_data["conditioning_pixel_values"] * 0.5 + 0.5)
                    
                    with torch.no_grad():
                        # Use your CUSTOM pipe (LoRA + ControlNet)
                        generated = self.val_pipe(val_data["caption"],
                                                  image=sketch_pil,
                                                  num_inference_steps=20
                                                  ).images[0]
                    
                    # Create a combined image (Sketch vs Result)
                    combined = Image.new('RGB', (512*2, 512))
                    combined.paste(sketch_pil.resize((512,512)), (0, 0))
                    combined.paste(generated.resize((512,512)), (512, 0))
                    
                    val_images.append(wandb.Image(combined, caption=f"Epoch {epoch}: {val_data['label']}"))
                
                    # Log images to WandB
                    wandb.log({"visual_evolution": val_images}, step=epoch)

                # 7. Save weights for Inference
                self.unet.save_pretrained(f"./checkpoints/lora-epoch-{epoch}")
                self.controlnet.save_pretrained(f"./checkpoints/controlnet-epoch-{epoch}")
                self.unet.save_pretrained("./lora-sketch-model")
                self.controlnet.save_pretrained("./controlnet-sketch-model")