import os
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image

class ZeroShotSketchDataset(Dataset):
    def __init__(self, root_dir, size=512):
        self.root_dir = root_dir
        self.size = size
        # Assuming folders: /photos and /sketches with matching filenames
        self.filenames = [f for f in os.listdir(os.path.join(root_dir, "photos"))]
        self.transform = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5])
        ])

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        name = self.filenames[idx]
        photo = Image.open(os.path.join(self.root_dir, "photos", name)).convert("RGB")
        sketch = Image.open(os.path.join(self.root_dir, "sketches", name)).convert("RGB")
        
        # Extract label from filename (e.g., "cat_01.jpg" -> "cat")
        label = name.split('_')[0]
        return {
            "pixel_values": self.transform(photo),
            "conditioning_pixel_values": self.transform(sketch),
            "caption": f"A high-quality photo of a {label}"
        }