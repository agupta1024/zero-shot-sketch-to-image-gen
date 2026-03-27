import os
from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms
# import kaggle
import numpy as np
import torch
import cv2
import random
# bash kaggle datasets download -d zara2099/tu-berlin-hand-sketch-image-dataset -p ./kaggle_data --unzip

class ZeroShotSketchDataset(Dataset):
    def __init__(self, root_dir, device):
        self.root_dir = root_dir
        self.sketch_dir = f'{root_dir}/TUBerlin/png_ready'
        self.photo_dir = f'{root_dir}/TUBerlin/ImageResized_ready'
        self.device = device
        self.download_dataset('zara2099/tu-berlin-hand-sketch-image-dataset', target_folder=root_dir)

    def get_train_test_split(self, sketch_path, n_train=30, n_test=10):
        # Path to sketches (usually has the most complete class list)
        all_classes = [d for d in os.listdir(sketch_path) if os.path.isdir(os.path.join(sketch_path, d))]
        random.shuffle(all_classes)
        train_classes = all_classes[:n_train]
        test_classes = all_classes[n_train : n_train + n_test]
        print(f"Training on {len(train_classes)} classes: {train_classes[:5]}...")
        print(f"Zero-Shot Testing on {len(test_classes)} classes: {test_classes[:5]}...")
        
        return train_classes, test_classes

    def download_dataset(self, dataset_ref, target_folder="./data"):
        if not os.path.exists(target_folder):
            os.makedirs(target_folder)
            print(f"Downloading {dataset_ref}...")
            # This downloads and unzips into the target_folder
            # kaggle.api.dataset_download_files(dataset_ref, path=target_folder, unzip=True)
            print("Download complete.")
        else:
            print(f"Dataset already exists at {target_folder}. Skipping download.")

class SketchDataset(ZeroShotSketchDataset):
    def __init__(self, root_dir, device, size=256, class_list=None):
        super().__init__(root_dir, device)
        self.sketch_dir = f'{root_dir}/TUBerlin/png_ready'
        self.photo_dir = f'{root_dir}/TUBerlin/ImageResized_ready'
        # Define standard transforms
        self.samples = []
        self.size = size
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]) # Map [0,1] to [-1,1] for Diffusion
        ])
        if class_list is not None:
            self.add_samples_from_class(class_list)
        # --- Prompt Templates ---
        self.complex_templates = [
            "A high-quality, 8k resolution photo of a {category}, studio lighting, sharp focus.",
            "A professional product photograph of a {category}, highly detailed textures, 4k.",
            "A detailed {category} placed on a neutral background, cinematic composition, masterpiece.",
            "A real-world {category} shown with natural lighting and professional depth of field.",
            "A sharp, macro-style photo of a {category}, rich colors and realistic materials."
        ]

    def add_samples_from_class(self, class_list):
        sketch_classes = set(os.listdir(self.sketch_dir))
        photo_classes = set(os.listdir(self.photo_dir))
        common_classes = sorted(list(sketch_classes.intersection(photo_classes)))

        for cls in class_list:
            if cls not in common_classes:
                print(f"Error: {cls} is not available in either photos or sketches. Skipping")
                continue
            self.append_to_sample_list(cls, self.sketch_dir, self.photo_dir)

    def append_to_sample_list(self, cls, sketch_dir, photo_dir):
        cls_sketches = [os.path.join(sketch_dir, cls, f) for f in os.listdir(os.path.join(sketch_dir, cls))]
        cls_photos = [os.path.join(photo_dir, cls, f) for f in os.listdir(os.path.join(photo_dir, cls))]
        for s_path in cls_sketches:
            p_path = random.choice(cls_photos)
            self.samples.append((s_path, p_path, cls))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # photo_path, label = self.samples[idx]
        sketch_path, photo_path, label = self.samples[idx]
        
        sketch = Image.open(sketch_path).convert("L")
        # ControlNet expects white lines on black background. 
        sketch = ImageOps.invert(sketch).convert("RGB")
        # Load and convert to RGB
        photo = Image.open(photo_path).convert("RGB")

        clean_label = label.replace("_", " ")
        prompt = random.choice(self.complex_templates).format(category=clean_label)

        return {
            "pixel_values": self.transform(photo),
            "conditioning_pixel_values": self.transform(sketch),
            "caption": prompt,
            "label": label
        }
    
    def get_canny_sketch(self, pixel_values):
        # Convert [-1, 1] tensor to [0, 255] numpy
        img = pixel_values.cpu().numpy().transpose(1, 2, 0)

        img = ((img + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        edge = cv2.Canny(img, 100, 200)
        edge = np.stack([edge]*3, axis=-1) 
        
        # 5. Back to Tensor (C, H, W) and normalize to [0, 1]
        # Note: ControlNet expects conditioning in [0, 1] range
        sketch = torch.from_numpy(edge).float().permute(2, 0, 1) / 255.0
        
        return sketch.to(self.device)

if __name__ == "__main__":
    ZeroShotSketchDataset('./')