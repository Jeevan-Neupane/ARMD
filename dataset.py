import os
from typing import List, Tuple
from PIL import Image
from torch.utils.data import Dataset

IMG_EXTENSIONS = (".jpg", ".jpeg", ".png")

class ARMDDataset(Dataset):
    classes = ["AMD", "Non-AMD"]
    def __init__(self, root_dir: str, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.images: List[Tuple[str, int]] = []
        for label, cls in enumerate(self.classes):
            cls_path = os.path.join(root_dir, cls)
            if not os.path.isdir(cls_path):
                continue
            for filename in os.listdir(cls_path):
                if filename.lower().endswith(IMG_EXTENSIONS):
                    self.images.append((os.path.join(cls_path, filename), label))
    def __len__(self):
        return len(self.images)
    def __getitem__(self, idx):
        img_path, label = self.images[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label

def count_class_images(root_dir: str) -> Tuple[int, int]:
    amd_dir = os.path.join(root_dir, "AMD")
    non_amd_dir = os.path.join(root_dir, "Non-AMD")
    count_amd = len([f for f in os.listdir(amd_dir) if f.lower().endswith(IMG_EXTENSIONS)]) if os.path.isdir(amd_dir) else 0
    count_non_amd = len([f for f in os.listdir(non_amd_dir) if f.lower().endswith(IMG_EXTENSIONS)]) if os.path.isdir(non_amd_dir) else 0
    return count_amd, count_non_amd
