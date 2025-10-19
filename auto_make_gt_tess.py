from pathlib import Path
from PIL import Image
import pytesseract

IMG_DIR = Path(r"E:/AIsecurity/learning_data")
GT_DIR  = Path(r"E:/AIsecurity/learning_data_gt")
GT_DIR.mkdir(parents=True, exist_ok=True)

# Tesseract 경로(설치 경로에 맞게 필요 시 수정)
pytesseract.pytesseract.tesseract_cmd = r"C:/Program Files/Tesseract-OCR/tesseract.exe"

images = sorted([p for p in IMG_DIR.iterdir() if p.suffix.lower() in {".png",".jpg",".jpeg",".tif",".tiff"}])
print(f"[INFO] {len(images)} images")

for i, img in enumerate(images, 1):
    try:
        txt = pytesseract.image_to_string(Image.open(img), lang="kor+eng")
    except Exception as e:
        print(f"[WARN] {img.name}: {e}")
        txt = ""
    (GT_DIR / f"{img.stem}.txt").write_text(txt, encoding="utf-8")
    print(f"[{i}/{len(images)}] {img.name} -> {len(txt)} chars")
print("✅ saved to", GT_DIR)
