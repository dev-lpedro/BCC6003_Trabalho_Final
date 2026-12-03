from pathlib import Path
import cv2
import pandas as pd

root = Path("dataset")
splits = ["train", "val", "test"]

counts = {split: {} for split in splits}
shapes = set()
extensions = set()
corrupted = []

for split in splits:
    for class_dir in sorted((root / split).iterdir()):
        if not class_dir.is_dir():
            continue

        files = [f for f in class_dir.iterdir() if f.is_file()]
        counts[split][class_dir.name] = len(files)

        for f in files:
            extensions.add(f.suffix.lower())
            img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            if img is None:
                corrupted.append(str(f))
            else:
                shapes.add(img.shape)

df = pd.DataFrame(counts).fillna(0).astype(int)
df["total"] = df.sum(axis=1)
df.loc["TOTAL"] = df.sum()

print(df)
print("\nExtensões:", extensions)
print(f"Shapes únicos ({len(shapes)}):", list(shapes)[:10])
print("Corrompidas:", len(corrupted))
