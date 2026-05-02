"""Training loop utilities for LoRA + Adapter/ControlNet sketch-to-image model."""

import os
import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm.auto import tqdm
import wandb


NEGATIVE_PROMPT = ("face, eye, person, man, woman, human, skin, "
                   "distorted features, uncanny, blurry background, "
                   "low quality, extra limbs, watermark, text, uncanny")


class ModelTraining:  # pylint: disable=too-many-instance-attributes
    """Encapsulates optimization, validation sampling, and checkpoint saving."""

    def __init__(self, builder, learning_rate=1e-4, adapter_conditioning=1.0, guidance=8.0):
        """Initialize training modules and runtime configuration."""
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
        self.adapter_conditioning = adapter_conditioning
        self.guidance = guidance

    def train(
        self,
        train_dataset,
        val_dataset,
        batch_size=1,
        load_adapter=True,
        num_epochs=10,
    ):  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals,too-many-statements,too-many-branches
        """Run the main optimization loop with periodic visual validation."""
        scale_kwargs = {}
        scale_kwargs["guidance_scale"] = self.guidance
        if load_adapter:
            scale_kwargs["adapter_conditioning_scale"] = self.adapter_conditioning
        else:
            scale_kwargs["controlnet_conditioning_scale"] = 0.7

        train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        trainable_params = self.builder.get_trainable_params()
        optimizer = torch.optim.AdamW(trainable_params, lr=self.lr)
        num_training_steps = len(train_dataloader) * num_epochs
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=num_training_steps,
            eta_min=1e-6,  # The lowest the LR will go
        )
        for epoch in range(num_epochs):
            self.unet.train()
            self.controlnet_adapter.train()
            # pbar = tqdm(train_dataloader, desc=f"Epoch {epoch}")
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
                    0,
                    self.noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=self.device,
                ).long()
                noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

                # 3. Get Text Embeddings
                inputs = self.tokenizer(
                    batch["caption"],
                    padding="max_length",
                    max_length=self.tokenizer.model_max_length,
                    truncation=True,
                    return_tensors="pt",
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
                raw_loss = F.mse_loss(model_pred.float(), noise.float(), reduction="none")
                raw_loss = raw_loss.mean(dim=list(range(1, len(raw_loss.shape))))

                # 2. Compute SNR for the current timesteps
                snr = self.compute_snr(self.noise_scheduler, timesteps)

                # 3. Calculate the Min-SNR weights
                # Cap loss weight so high-signal steps don't overwhelm gradients.
                mse_loss_weights = torch.stack(
                    [snr, 5.0 * torch.ones_like(snr)], dim=1
                ).min(dim=1)[0] / snr

                # 4. Apply weights and take the final mean
                loss = raw_loss * mse_loss_weights
                loss = loss.mean()
                # loss = F.mse_loss(model_pred.float(), noise.float(), reduction="mean")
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
                    "raw_mse_loss": raw_loss.mean().item(),
                    "snr_mean": snr.mean().item(),
                    "gradient_global_norm": total_norm,
                    "learning_rate": scheduler.get_last_lr()[0],
                })

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                # pbar.set_postfix(loss=loss.item())
                progress_bar.update(1)
                progress_bar.set_postfix(loss=loss.item())

            # --- VALIDATION LOGGING (Every 5 Epochs) ---
            if os.getenv('GITHUB_ACTIONS') == 'true':
                continue  # Skip validation during CI runs to save time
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
                    sketch_pil = transforms.ToPILImage()(
                        val_data["conditioning_pixel_values"] * 0.5 + 0.5
                    )

                    with torch.no_grad():
                        # Use your CUSTOM pipe (LoRA + ControlNet)
                        generated = self.val_pipe(
                            val_data["caption"],
                            negative_prompt=NEGATIVE_PROMPT,
                            image=sketch_pil,
                            num_inference_steps=40,
                            **scale_kwargs,
                        ).images[0]

                    # Create a combined image (Sketch vs Result)
                    combined = Image.new('RGB', (512*2, 512))
                    combined.paste(sketch_pil.resize((512, 512)), (0, 0))
                    combined.paste(generated.resize((512, 512)), (512, 0))

                    val_images.append(
                        wandb.Image(
                            combined,
                            caption=f"Epoch {epoch}: {val_data['label']}",
                        )
                    )

                    # Log images to WandB
                    wandb.log({"visual_evolution": val_images}, step=epoch)

            # 7. Save weights for Inference (disabled to save disk space)
            # self.unet.save_pretrained(f"./checkpoints/lora-epoch-{epoch}")
            # self.controlnet.save_pretrained(f"./checkpoints/controlnet-epoch-{epoch}")
        # self.unet.save_pretrained("./lora-sketch-model")
        # self.controlnet_adapter.save_pretrained("./controlnet_adapter-sketch-model")

    def compute_snr(self, noise_scheduler, timesteps):
        """
        Computes SNR as per https://arxiv.org/abs/2303.09556
        """
        alphas_cumprod = noise_scheduler.alphas_cumprod
        sqrt_alphas_cumprod = alphas_cumprod**0.5

        # Expand to match the batch size
        sqrt_alphas_cumprod = sqrt_alphas_cumprod.to(device=timesteps.device)[timesteps].float()
        while len(sqrt_alphas_cumprod.shape) < len(timesteps.shape):
            sqrt_alphas_cumprod = sqrt_alphas_cumprod[..., None]

        alpha = sqrt_alphas_cumprod
        sigma = (1.0 - alpha**2)**0.5

        # Compute SNR
        snr = (alpha / sigma) ** 2
        return snr
