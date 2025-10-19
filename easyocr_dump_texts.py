# -*- coding: utf-8 -*-
"""
EasyOCR 전용 원문 텍스트 추출 + 속도 로깅
- 입력:  E:/AIsecurity/sample30/*.png (이미지 30장 가정)
- 출력:  E:/AIsecurity/ocr_texts_easyocr/*.txt (원문 그대로)
        E:/AIsecurity/ocr_texts_easyocr/times.csv (파일별 추론시간/에러)

GT(sample30_gt)는 읽지도, 쓰지도 않음 (안전).
"""

from pathlib import Path
from time import time
import csv

IMG_DIR  = Path(r"E:/AIsecurity/sample30")
OUT_DIR  = Path(r"E:/AIsecurity/ocr_texts_easyocr")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def list_images(p: Path):
    return sorted([x for x in p.iterdir() if x.suffix.lower() in {".png",".jpg",".jpeg",".tif",".tiff"}])

def run_easyocr(gpu=False):
    try:
        import easyocr
    except Exception as e:
        raise RuntimeError(f"EasyOCR import 실패: {e}")

    try:
        reader = easyocr.Reader(['ko','en'], gpu=gpu)
    except Exception as e:
        raise RuntimeError(f"EasyOCR 초기화 실패: {e}")

    rows = []
    for img in list_images(IMG_DIR):
        t0 = time(); err = ""; txt = ""
        try:
            res = reader.readtext(str(img), detail=1)
            txt = "\n".join([t[1] for t in res]).strip()
        except Exception as e:
            err = f"EasyOCR err: {e}"
            txt = ""
        (OUT_DIR / f"{img.stem}.txt").write_text(txt, encoding="utf-8")
        rows.append({"engine":"easyocr","file":img.name,"time_ms":round((time()-t0)*1000,1),"error":err})
        print(f"[OK] {img.name} -> {len(txt)} chars  ({rows[-1]['time_ms']} ms)")

    with (OUT_DIR/"times.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["engine","file","time_ms","error"])
        w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    # GPU가 문제를 일으키는 환경이 많아서 기본은 CPU로.
    run_easyocr(gpu=False)
    print(f"[DONE] Saved to {OUT_DIR}")
