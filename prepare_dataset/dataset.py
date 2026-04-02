"""Dataset helpers for zero-shot sketch/photo training and evaluation."""

# pylint: disable=line-too-long,too-many-arguments,too-many-positional-arguments

import os
import random

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

# bash kaggle datasets download -d zara2099/tu-berlin-hand-sketch-image-dataset -p ./kaggle_data --unzip


class ZeroShotSketchDataset:   # pylint: disable=too-few-public-methods
    """Utility class to create deterministic train/test category splits."""

    def __init__(self, sketch_dir, photo_dir, device):
        self.sketch_dir = sketch_dir
        self.photo_dir = photo_dir
        self.device = device

    def get_train_test_split(self, sketch_path, n_train=30, n_test=10):
        """Return class-name split for train and zero-shot test subsets."""
        # Path to sketches (usually has the most complete class list)
        all_classes = sorted(
            [d for d in os.listdir(sketch_path) if os.path.isdir(os.path.join(sketch_path, d))]
        )
        # random.shuffle(all_classes)
        train_classes = all_classes[:n_train]
        test_classes = all_classes[n_train : n_train + n_test]
        print(f"Training on {len(train_classes)} classes: {train_classes[:5]}...")
        print(f"Zero-Shot Testing on {len(test_classes)} classes: {test_classes[:5]}...")

        return train_classes, test_classes


class SketchDataset(ZeroShotSketchDataset):
    """PyTorch dataset with paired sketch and photo entries plus prompts."""

    def __init__(
        self,
        sketch_dir,
        photo_dir,
        device,
        mode="adapter",
        size=256,
        class_list=None,
    ):
        super().__init__(sketch_dir, photo_dir, device)
        self.sketch_dir_dir = sketch_dir
        self.photo_dir = photo_dir
        self.mode = mode
        # Define standard transforms
        self.samples = []
        self.size = size
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])  # Map [0,1] to [-1,1] for Diffusion
        ])
        if class_list is not None:
            self.add_samples_from_class(class_list)
        # --- Prompt Templates ---
        # self.complex_templates = [
        #     "A high-quality, 8k resolution photo of a {category}, studio lighting, sharp focus, isolated, no people.",
        #     "A professional product photograph of a {category}, highly detailed textures, 4k, no human features.",
        #     "A detailed {category} placed on a neutral table, cinematic composition, masterpiece, still life.",
        #     "A real-world {category} shown with natural lighting, professional depth of field, non-human subject.",
        #     "A sharp, macro-style photo of a {category}, rich colors and realistic materials, product shot."
        # ]
        self.complex_templates = [
            "A professional product photograph of a {category}, professional product photograph, 8k, highly detailed textures, sharp focus, isolated.",
            "A sharp macro-style photo of a {category}, sharp macro-style photo, realistic materials, studio lighting, high resolution.",
            "A detailed {category} on a neutral background, detailed {category}, cinematic composition, masterpiece, 4k photo.",
            "A real-world {category}, real-world {category}, natural lighting, professional depth of field, sharp edges.",
            "High-quality 8k resolution photo of a {category}, high-quality 8k, realistic textures, cinematic lighting.",
        ]

        # self.complex_templates = [
        #     "A high-quality, 8k resolution photo of a {category}, studio lighting, sharp focus.",
        #     "A professional product photograph of a {category}, highly detailed textures, 4k.",
        #     "A detailed {category} placed on a neutral background, cinematic composition, masterpiece.",
        #     "A real-world {category} shown with natural lighting and professional depth of field.",
        #     "A sharp, macro-style photo of a {category}, rich colors and realistic materials."
        # ]

    def add_samples_from_class(self, class_list):
        """Populate internal sample list for the selected class names."""
        sketch_classes = set(os.listdir(self.sketch_dir))
        photo_classes = set(os.listdir(self.photo_dir))
        common_classes = sorted(list(sketch_classes.intersection(photo_classes)))

        for cls in class_list:
            if cls not in common_classes:
                print(f"Error: {cls} is not available in either photos or sketches. Skipping")
                continue
            self.append_to_sample_list(cls, self.sketch_dir, self.photo_dir)

    def append_to_sample_list(self, cls, sketch_dir, photo_dir):
        """Append sketch/photo path tuples for a given class."""
        cls_sketches = [os.path.join(sketch_dir, cls, f) for f in os.listdir(os.path.join(sketch_dir, cls))]
        for s_path in cls_sketches:
            file_name = os.path.basename(s_path)
            photo_id = file_name.split('-')[0]
            # Reconstruct the photo filename
            p_file = f"{photo_id}.jpg"
            p_path = os.path.join(photo_dir, cls, p_file)
            # print(f"Adding Sample - Sketch: {s_path} | Photo: {p_path} | Label: {cls}")
            self.samples.append((s_path, p_path, cls))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        """Return transformed photo, conditioning sketch, prompt, and metadata."""
        # photo_path, label = self.samples[idx]
        sketch_path, photo_path, label = self.samples[idx]
        sketch = Image.open(sketch_path).convert("L")
        if self.mode == "controlnet":
            # ControlNet wants White lines / Black bg
            sketch = ImageOps.invert(sketch)
        else:
            # T2I-Adapter Sketch wants Black lines / White bg
            pass
        # Load and convert to RGB
        photo = Image.open(photo_path).convert("RGB")

        clean_label = label.replace("_", " ")
        prompt = random.choice(self.complex_templates).format(category=clean_label)

        return {
            "pixel_values": self.transform(photo),
            "conditioning_pixel_values": self.transform(sketch),
            "caption": prompt,
            "label": label,
            "p_path": photo_path,
        }

    def get_canny_sketch(self, pixel_values):
        """Compute a 3-channel canny map tensor from normalized image tensor."""
        # Convert [-1, 1] tensor to [0, 255] numpy
        img = pixel_values.cpu().numpy().transpose(1, 2, 0)

        img = ((img + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        # pylint: disable=no-member
        edge = cv2.Canny(img, 100, 200)
        edge = np.stack([edge] * 3, axis=-1)

        # 5. Back to Tensor (C, H, W) and normalize to [0, 1]
        # Note: ControlNet expects conditioning in [0, 1] range
        sketch = torch.from_numpy(edge).float().permute(2, 0, 1) / 255.0

        return sketch.to(self.device)

if __name__ == "__main__":
    pass
