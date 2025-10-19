from pathlib import Path

def build_gt(split_dir: Path, out_gt: Path):
    lines = []
    for ptn in ("*.png","*.jpg","*.jpeg","*.bmp","*.tif","*.tiff"):
        for img in sorted(split_dir.glob(ptn)):
            lab = img.with_suffix(".txt")
            if not lab.exists():
                continue
            txt = lab.read_text(encoding="utf-8").strip()
            lines.append(f"{img.name}\t{txt}\n")  # 같은 폴더에서 상대경로로 사용
    out_gt.write_text("".join(lines), encoding="utf-8")
    print(f"wrote {out_gt}  {len(lines)} samples")

if __name__ == "__main__":
    root = Path(r"E:/AIsecurity/ocr_data")
    build_gt(root/"train", root/"train_gt.txt")
    build_gt(root/"val",   root/"val_gt.txt")
