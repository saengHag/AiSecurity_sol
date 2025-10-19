# -*- coding: utf-8 -*-
"""
엔진별 원문 OCR 텍스트 저장 + 속도 로깅(견고 버전)
- PaddleOCR: 빈 결과면 전처리 후 재시도 -> 그래도 비면 'empty'만 로깅하고 계속
- EasyOCR: import 실패하거나 torch 문제면 자동 스킵
- Tesseract: 정상 추출
- 결과는 오직 E:/AIsecurity/ocr_texts/ 아래에만 저장 (GT는 읽기 전용)

생성물:
E:/AIsecurity/ocr_texts/
 ├─ tesseract/*.txt
 ├─ paddle/*.txt
 ├─ easyocr/*.txt  (문제 있으면 생략될 수 있음)
 └─ times.csv  (engine,file,time_ms,error)
"""

from pathlib import Path
from time import time
import csv
import sys

# -------- 경로 설정 --------
IMG_DIR  = Path(r"E:/AIsecurity/sample30")
OUT_ROOT = Path(r"E:/AIsecurity/ocr_texts"); OUT_ROOT.mkdir(parents=True, exist_ok=True)

# (선택) Tesseract 경로 (설치 경로가 다르면 수정)
TESS_EXE = r"C:/Program Files/Tesseract-OCR/tesseract.exe"

# -------- 공통 유틸 --------
def list_images(img_dir: Path):
    return sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".png",".jpg",".jpeg",".tif",".tiff"}])

def preprocess_for_ocr(in_path: Path):
    """연한 글자/배경 무늬 대응: CLAHE -> 약블러 -> Otsu -> 리사이즈(긴 변 1280)"""
    import cv2, numpy as np
    img = cv2.imread(str(in_path), cv2.IMREAD_COLOR)
    if img is None: return None
    h, w = img.shape[:2]
    scale = 1280.0 / max(h, w)
    if scale < 1.0:
        img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)
    gray  = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
    blur  = cv2.GaussianBlur(clahe, (3,3), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    # 임시 파일 경로 반환
    tmp = OUT_ROOT / "_tmp_preproc.png"
    import cv2 as _cv2
    _cv2.imwrite(str(tmp), th)
    return tmp

# -------- 엔진별 러너 --------
def run_tesseract():
    from PIL import Image
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = TESS_EXE

    out_dir = OUT_ROOT / "tesseract"; out_dir.mkdir(exist_ok=True, parents=True)
    rows = []
    for img in list_images(IMG_DIR):
        t0 = time(); err = ""; txt = ""
        try:
            txt = pytesseract.image_to_string(Image.open(img), lang="kor+eng")
        except Exception as e:
            err = f"Tesseract err: {e}"
            txt = ""
        (out_dir / f"{img.stem}.txt").write_text(txt, encoding="utf-8")
        rows.append({"engine":"tesseract","file":img.name,"time_ms":round((time()-t0)*1000,1),"error":err})
    return rows

def run_paddle():
    # 한글 계정/경로 문제 회피: 세션에서 HOME/USERPROFILE을 ASCII 경로로 잡아두면 더 안전
    from paddleocr import PaddleOCR
    ocr = PaddleOCR(
        lang='korean', use_angle_cls=True, show_log=False, use_gpu=False,
        det_db_box_thresh=0.2,   # 낮춰서 넉넉히
        det_db_thresh=0.2,
        det_db_unclip_ratio=1.8,
        drop_score=0.1,
        rec=True
    )
    out_dir = OUT_ROOT / "paddle"; out_dir.mkdir(exist_ok=True, parents=True)
    rows = []

    for img in list_images(IMG_DIR):
        t0 = time(); err_tags = []; txt = ""

        # 1) 원본으로 1차
        try:
            res = ocr.ocr(str(img), cls=True)
            texts = []
            if isinstance(res, list):
                for line in res:
                    if isinstance(line, list):
                        for det in line:
                            if len(det)>=2 and isinstance(det[1], tuple):
                                s, conf = det[1]
                                if (s or "").strip():
                                    texts.append(s)
            txt = "\n".join(texts).strip()
        except Exception as e:
            err_tags.append(f"Paddle1:{e!s}")
            txt = ""

        # 2) 빈 결과면 전처리 후 재시도
        preproc_used = False
        if not txt:
            tmp = preprocess_for_ocr(img)
            if tmp is not None:
                preproc_used = True
                try:
                    res = ocr.ocr(str(tmp), cls=True)
                    texts = []
                    if isinstance(res, list):
                        for line in res:
                            if isinstance(line, list):
                                for det in line:
                                    if len(det)>=2 and isinstance(det[1], tuple):
                                        s, conf = det[1]
                                        if (s or "").strip():
                                            texts.append(s)
                    txt = "\n".join(texts).strip()
                except Exception as e2:
                    err_tags.append(f"Paddle2:{e2!s}")
                    txt = ""

                # 전처리 임시파일 정리
                try:
                    tmp.unlink(missing_ok=True)
                except Exception:
                    pass

        if not txt:
            err_tags.append("empty")

        (out_dir / f"{img.stem}.txt").write_text(txt, encoding="utf-8")
        tag = ",".join(err_tags) + (",preproc" if preproc_used else "")
        rows.append({"engine":"paddle","file":img.name,"time_ms":round((time()-t0)*1000,1),"error":tag.strip(",")})
    return rows

def run_easyocr():
    # EasyOCR는 torch 의존. 실패하면 스킵.
    try:
        import easyocr
    except Exception as e:
        print("[WARN] EasyOCR import failed -> skip:", e)
        return []
    out_dir = OUT_ROOT / "easyocr"; out_dir.mkdir(exist_ok=True, parents=True)
    rows = []
    try:
        reader = easyocr.Reader(['ko','en'], gpu=False)  # CPU 강제
    except Exception as e:
        print("[WARN] EasyOCR init failed -> skip:", e)
        return []

    for img in list_images(IMG_DIR):
        t0 = time(); err = ""; txt = ""
        try:
            res = reader.readtext(str(img), detail=1)
            txt = "\n".join([t[1] for t in res]).strip()
        except Exception as e:
            err = f"EasyOCR err: {e}"
            txt = ""
        (out_dir / f"{img.stem}.txt").write_text(txt, encoding="utf-8")
        rows.append({"engine":"easyocr","file":img.name,"time_ms":round((time()-t0)*1000,1),"error":err})
    return rows

# -------- 메인 --------
if __name__ == "__main__":
    all_rows = []
    try:
        all_rows += run_tesseract()
    except Exception as e:
        print("[WARN] Tesseract run failed:", e)
    try:
        all_rows += run_paddle()
    except Exception as e:
        print("[WARN] Paddle run failed:", e)
    try:
        all_rows += run_easyocr()
    except Exception as e:
        print("[WARN] EasyOCR run failed:", e)

    with (OUT_ROOT/"times.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["engine","file","time_ms","error"])
        w.writeheader(); w.writerows(all_rows)

    print("[OK] Saved to", OUT_ROOT)
