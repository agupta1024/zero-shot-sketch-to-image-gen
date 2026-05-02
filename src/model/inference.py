"""Module for generating and saving images from the trained model."""
import os
from PIL import Image

import torch
from tqdm import tqdm
from torchvision import transforms

NEGATIVE_PROMPT = (
    "face, eye, person, man, woman, human, skin, "
    "distorted features, uncanny, blurry background, "
    "low quality, extra limbs, watermark, text, uncanny"
)
RESIZED_IMG_SIZE = 512


class GenerateImages:  # pylint: disable=too-few-public-methods
    """Generate and save images using the trained model."""

    def __init__(self, builder):
        """Initialize GenerateImages with a model builder.

        Args:
            builder: Model builder instance with custom_pipe and baseline_pipe.
        """
        self.builder = builder

    def _get_scale_kwargs(self, adapter_conditioning):
        """Get scale kwargs for the pipe based on builder mode.

        Args:
            adapter_conditioning: Conditioning scale for adapter mode.

        Returns:
            dict: Scale kwargs for the pipe.
        """
        scale_kwargs = {}
        if self.builder.mode == "adapter":
            scale_kwargs["adapter_conditioning_scale"] = adapter_conditioning
        else:
            scale_kwargs["controlnet_conditioning_scale"] = 0.7
        return scale_kwargs

    def _save_combined_images(  # pylint: disable=too-many-arguments,too-many-positional-arguments
        self, idx, label, category_path, sketch_pil, img_gen, real_photo_pil
    ):
        """Save combined image variations.

        Args:
            idx: Sample index.
            label: Class label.
            category_path: Directory to save images.
            sketch_pil: Sketch PIL image.
            img_gen: Generated PIL image.
            real_photo_pil: Real photo PIL image.
        """
        img_size = RESIZED_IMG_SIZE

        # Sketch + Generated
        combined = Image.new("RGB", (img_size * 2, img_size))
        combined.paste(sketch_pil.resize((img_size, img_size)), (0, 0))
        combined.paste(img_gen.resize((img_size, img_size)), (img_size, 0))
        combined.save(
            os.path.join(category_path, f"{label}_{idx}_combined.png")
        )

        # Sketch + Generated + Real
        combined_real = Image.new("RGB", (img_size * 3, img_size))
        combined_real.paste(
            sketch_pil.resize((img_size, img_size)), (0, 0)
        )
        combined_real.paste(
            img_gen.resize((img_size, img_size)), (img_size, 0)
        )
        combined_real.paste(
            real_photo_pil.resize((img_size, img_size)), (img_size * 2, 0)
        )
        combined_real.save(
            os.path.join(category_path, f"{label}_{idx}_combined_real.png")
        )

    def generate_samples(  # pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
        self,
        test_dataset,
        save_root="./",
        adapter_conditioning=1.0,
        use_custom=True,
        num_samples_per_class=1,
    ):
        """Generate and save images for test dataset.

        Args:
            test_dataset: Dataset with test samples.
            save_root: Root directory to save generated images.
            adapter_conditioning: Conditioning scale for adapter mode.
            use_custom: Whether to use custom pipe or baseline pipe.
            num_samples_per_class: Number of samples to generate per class.
        """
        pipe = (
            self.builder.custom_pipe
            if use_custom
            else self.builder.baseline_pipe
        )
        test_labels = sorted(
            {test_dataset[i]["label"] for i in range(len(test_dataset))}
        )

        scale_kwargs = self._get_scale_kwargs(adapter_conditioning)

        for label in test_labels:
            category_path = os.path.join(save_root, label)
            os.makedirs(category_path, exist_ok=True)

            target_indices = [
                i
                for i in range(len(test_dataset))
                if test_dataset[i]["label"] == label
            ][: num_samples_per_class]

            for idx in tqdm(target_indices, desc=f"Generating {label}"):
                data = test_dataset[idx]
                sketch_pil = transforms.ToPILImage()(
                    data["conditioning_pixel_values"] * 0.5 + 0.5
                )
                prompt = data["caption"]
                real_photo_pil = Image.open(data["p_path"]).convert("RGB")

                with torch.no_grad():
                    img_gen = pipe(
                        prompt,
                        negative_prompt=NEGATIVE_PROMPT,
                        image=sketch_pil,
                        num_inference_steps=40,
                        guidance_scale=8.0,
                        **scale_kwargs,
                    ).images[0]

                img_gen.save(
                    os.path.join(category_path, f"{label}_{idx}.png")
                )

                self._save_combined_images(
                    idx, label, category_path, sketch_pil, img_gen,
                    real_photo_pil
                )
