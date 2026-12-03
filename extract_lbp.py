from pathlib import Path
import cv2
import numpy as np
from skimage.feature import local_binary_pattern
from tqdm import tqdm


def load_image(path, size=(64, 64)):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3] / 255.0
        gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
        img = (gray * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return cv2.resize(img, size)


def lbp_grid(img, grid=4):
    lbp = local_binary_pattern(img, P=8, R=1, method="uniform")
    h, w = lbp.shape
    ch, cw = h // grid, w // grid
    hists = []
    for r in range(grid):
        for c in range(grid):
            cell = lbp[r * ch:(r + 1) * ch, c * cw:(c + 1) * cw]
            hist, _ = np.histogram(cell, bins=10, range=(0, 10))
            hists.append(hist.astype(np.float32) / (hist.sum() + 1e-7))
    return np.concatenate(hists)


def extract_split(split):
    split_dir = Path("dataset") / split
    class_dirs = [d for d in split_dir.iterdir() if d.is_dir()]
    class_dirs.sort()

    X = []
    for class_dir in class_dirs:
        for img_path in tqdm(sorted(class_dir.iterdir()), desc=f"lbp/{split}/{class_dir.name}"):
            X.append(lbp_grid(load_image(img_path)))

    np.save(f"features/lbp_{split}.npy", np.array(X, dtype=np.float32))


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        extract_split(split)
