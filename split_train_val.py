from pathlib import Path
import random, shutil

ROOT = Path(r"E:/AIsecurity/ocr_data")
RAW = ROOT/"raw"
TRAIN = ROOT/"train"
VAL = ROOT/"val"
TRAIN.mkdir(parents=True, exist_ok=True)
VAL.mkdir(parents=True, exist_ok=True)

random.seed(7)
val_ratio = 0.1  # 10%를 val로

pairs = []
for img in list(RAW.glob("*.png")) + list(RAW.glob("*.jpg")):
    txt = img.with_suffix(".txt")
    if txt.exists():
        pairs.append((img, txt))

random.shuffle(pairs)
cut = int(len(pairs) * (1 - val_ratio))
train_pairs = pairs[:cut]
val_pairs = pairs[cut:]

def move_pairs(pairs, dest):
    for img, txt in pairs:
        shutil.copy2(img, dest/img.name)
        shutil.copy2(txt, dest/txt.name)

move_pairs(train_pairs, TRAIN)
move_pairs(val_pairs, VAL)
print(f"train={len(train_pairs)}, val={len(val_pairs)}")
