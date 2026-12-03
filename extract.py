import cv2
import numpy as np
from skimage.feature import hog
from pathlib import Path
from tqdm import tqdm


def load_image(path, size=(64, 64)):
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img.ndim == 3 and img.shape[2] == 4:
        alpha = img[:, :, 3] / 255.0
        gray = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2GRAY)
        img = (gray * alpha + 255 * (1 - alpha)).astype(np.uint8)
    return cv2.resize(img, size)

def extract_split(split):
    split_dir = Path("dataset") / split
    X, y = [], []
    
    class_dirs = []

    for d in split_dir.iterdir():
        if d.is_dir():
            class_dirs.append(d)

    class_dirs.sort()

    for label, class_dir in enumerate(class_dirs):
        files = sorted(class_dir.iterdir())
        
        for img_path in tqdm(files, desc=f"{split}/{class_dir.name}"):
            img = load_image(img_path)
            features = hog(
                img,
                orientations=9,
                pixels_per_cell=(8,8),
                cells_per_block=(2,2),
                feature_vector=True,
            ).astype(np.float32)

            X.append(features)
            y.append(label)

    Path("features").mkdir(exist_ok=True)
    np.save(f"features/hog_{split}.npy", np.array(X, dtype=np.float32))
    np.save(f"features/y_{split}.npy", np.array(y, dtype=np.int32))


if __name__ == "__main__":
    for split in ["train", "val", "test"]:
        extract_split(split)

