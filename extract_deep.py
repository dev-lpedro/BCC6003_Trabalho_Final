from pathlib import Path
import cv2
import numpy as np
from PIL import Image
import timm
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

MODELS = {
    "resnet18": "resnet18",
    "densenet121": "densenet121",
    "mobilenetv2": "mobilenetv2_100",
}

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_image_paths(split):
    split_dir = Path("dataset") / split
    class_dirs = []
    for d in split_dir.iterdir():
        if d.is_dir():
            class_dirs.append(d)
    class_dirs.sort()

    paths = []
    for class_dir in class_dirs:
        files = sorted(class_dir.iterdir())
        paths.extend(files)
    return paths


class SymbolDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths = paths
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = cv2.imread(str(self.paths[idx]), cv2.IMREAD_UNCHANGED)
        if img.ndim == 3 and img.shape[2] == 4:
            alpha = img[:, :, 3] / 255.0
            gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
            img = (gray * alpha + 255 * (1 - alpha)).astype(np.uint8)
        rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        return self.transform(Image.fromarray(rgb))


def extract_model(short_name, timm_name):
    print(f"\n=== Extraindo: {short_name} ({DEVICE}) ===")
    model = timm.create_model(timm_name, pretrained=True, num_classes=0)
    model.to(DEVICE).eval()

    config = timm.data.resolve_model_data_config(model)
    transform = timm.data.create_transform(**config, is_training=False)

    Path("features").mkdir(exist_ok=True)

    for split in ["train", "val", "test"]:
        paths = get_image_paths(split)
        loader = DataLoader(
            SymbolDataset(paths, transform),
            batch_size=64,
            shuffle=False,
            num_workers=2,
            pin_memory=True,
        )

        feats = []
        with torch.inference_mode(), torch.amp.autocast("cuda"):
            for batch in tqdm(loader, desc=f"{short_name}/{split}"):
                batch = batch.to(DEVICE, non_blocking=True)
                out = model(batch)
                feats.append(out.float().cpu().numpy())

        X = np.concatenate(feats, axis=0).astype(np.float32)
        np.save(f"features/{short_name}_{split}.npy", X)
        print(f"Salvo: features/{short_name}_{split}.npy -> shape {X.shape}")

    del model
    torch.cuda.empty_cache()


if __name__ == "__main__":
    for short_name, timm_name in MODELS.items():
        extract_model(short_name, timm_name)
