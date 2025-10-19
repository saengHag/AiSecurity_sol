# -*- coding: utf-8 -*-
"""
OCR 벤치마크 (EasyOCR 결과는 외부 폴더에서 읽기)
- 이미지:  E:/AIsecurity/sample30/*.png
- GT:      E:/AIsecurity/sample30_gt/*.txt
- 출력:    E:/AIsecurity/results_ocr30/{per_image.csv, summary.csv}

엔진별 처리방식
- Tesseract: 현시점 실행 → 텍스트/시간 측정 (전처리 + timeout 포함)
- PaddleOCR: 현시점 실행 → 텍스트/시간 측정 (CPU 강제, 캐시 이슈 회피 권장)
- EasyOCR:   미리 저장된 txt를 폴더에서 읽음 (있다면 times.csv의 시간도 병합)
"""

from pathlib import Path
import time, re, csv
from typing import Dict, List, Tuple, Any

# ---------------- 경로 설정 (필요시 수정) ----------------
IMG_DIR   = Path(r"E:/AIsecurity/sample30")
GT_DIR    = Path(r"E:/AIsecurity/sample30_gt")
OUT_DIR   = Path(r"E:/AIsecurity/results_ocr30"); OUT_DIR.mkdir(parents=True, exist_ok=True)

# EasyOCR 사전 추출 결과 폴더(이미 만들어둔 곳)
EASY_TXT_DIR   = Path(r"E:/AIsecurity/ocr_texts_easyocr")  # *.txt 모음
EASY_TIMES_CSV = EASY_TXT_DIR / "times.csv"                 # 있으면 평균속도 병합

# Tesseract 실행 파일 경로(설치 경로 다르면 수정)
TESS_EXE = r"C:/Program Files/Tesseract-OCR/tesseract.exe"

# ---------------- 공통 함수 ----------------
def normalize(s: str) -> str:
    """줄바꿈/탭을 공백 하나로, 양끝 공백 제거 (대소문자/문장부호는 유지)"""
    return re.sub(r"\s+", " ", s.replace("\r", " ").replace("\n", " ")).strip()

def levenshtein(a: List[Any], b: List[Any]) -> int:
    la, lb = len(a), len(b)
    if la == 0: return lb
    if lb == 0: return la
    dp = list(range(lb + 1))
    for i in range(1, la + 1):
        prev = dp[0]; dp[0] = i
        ai = a[i-1]
        for j in range(1, lb + 1):
            cur = dp[j]
            cost = 0 if ai == b[j-1] else 1
            dp[j] = min(dp[j] + 1, dp[j-1] + 1, prev + cost)
            prev = cur
    return dp[lb]

def cer(ref: str, hyp: str) -> float:  # 문자 오류율
    return levenshtein(list(ref), list(hyp)) / max(1, len(ref))

def wer(ref: str, hyp: str) -> float:  # 단어 오류율
    return levenshtein(ref.split(), hyp.split()) / max(1, len(ref.split()))

def list_images(img_dir: Path) -> List[Path]:
    return sorted([p for p in img_dir.iterdir() if p.suffix.lower() in {".png",".jpg",".jpeg",".tif",".tiff"}])

# ---------------- Tesseract: 전처리 + timeout ----------------
from PIL import Image, ImageOps

def fast_preprocess(pil_img: Image.Image, max_side: int = 1800) -> Image.Image:
    """속도 안정화를 위한 리사이즈 + 흑백 + 약한 대비 보정"""
    w, h = pil_img.size
    scale = min(1.0, max_side / float(max(w, h)))
    if scale < 1.0:
        pil_img = pil_img.resize((int(w*scale), int(h*scale)), Image.LANCZOS)
    pil_img = ImageOps.grayscale(pil_img)
    pil_img = ImageOps.autocontrast(pil_img, cutoff=1)
    return pil_img

def run_tesseract(img_path: Path, timeout_s: int = 15) -> str:
    from PIL import Image
    import pytesseract
    pytesseract.pytesseract.tesseract_cmd = TESS_EXE

    img = Image.open(img_path)
    img = fast_preprocess(img, max_side=1800)

    # OEM 1(LSTM), PSM 6(균일 블록) → 서식 문서에서 안정적
    config = "--oem 1 --psm 6"
    try:
        txt = pytesseract.image_to_string(
            img, lang="kor+eng", config=config, timeout=timeout_s
        )
    except pytesseract.TesseractError:
        txt = ""  # timeout 포함 예외 시 빈 문자열
    except Exception:
        txt = ""
    return txt

# ---------------- PaddleOCR: 현시점 실행 ----------------
_paddle = None
def init_paddle():
    """최초 1회만 초기화"""
    global _paddle
    if _paddle is None:
        from paddleocr import PaddleOCR
        _paddle = PaddleOCR(
            lang='korean', use_angle_cls=True, show_log=False, use_gpu=False
        )
    return _paddle

def run_paddle(img_path: Path) -> str:
    ocr = init_paddle()
    result = ocr.ocr(str(img_path), cls=True)
    texts: List[str] = []
    if isinstance(result, list):
        for line in result:
            if isinstance(line, list):
                for det in line:
                    if len(det) >= 2 and isinstance(det[1], tuple):
                        s = det[1][0] or ""
                        if s.strip():
                            texts.append(s)
    return "\n".join(texts)

# ---------------- EasyOCR: 외부 폴더에서 읽기 ----------------
def load_easy_text(img_stem: str) -> str:
    p = EASY_TXT_DIR / f"{img_stem}.txt"
    if p.exists():
        return p.read_text(encoding="utf-8", errors="ignore")
    return ""  # 없으면 공백

def load_easy_times() -> Dict[str, float]:
    """times.csv -> { '파일명.png': time_ms } (없으면 빈 dict)"""
    data: Dict[str, float] = {}
    if EASY_TIMES_CSV.exists():
        try:
            with open(EASY_TIMES_CSV, "r", encoding="utf-8") as f:
                r = csv.DictReader(f)
                for row in r:
                    fn = row.get("file", "")
                    t  = row.get("time_ms", "")
                    if fn:
                        try:
                            data[fn] = float(t)
                        except:
                            pass
        except Exception:
            pass
    return data

# ---------------- 메인 평가 루프 ----------------
def main():
    images = list_images(IMG_DIR)
    easy_time_map = load_easy_times()

    per_rows: List[Dict[str, Any]] = []
    summary:  List[Dict[str, Any]] = []

    # (name, callable, mode)  mode: "run"=지금 실행, "read"=파일에서 읽기
    engines: List[Tuple[str, Any, str]] = [
        ("tesseract", run_tesseract, "run"),
        ("paddle",    run_paddle,    "run"),
        ("easyocr",   load_easy_text,"read"),
    ]

    for name, fn, mode in engines:
        total_cer = total_wer = 0.0
        total_time = 0.0
        n_imgs = 0

        for img in images:
            gt_file = GT_DIR / f"{img.stem}.txt"
            if not gt_file.exists():
                continue

            ref = normalize(gt_file.read_text(encoding="utf-8", errors="ignore"))

            # ✅ 항상 기본값을 먼저 넣어둔다 (안전)
            hyp_raw: str = ""
            t_ms: float = float("nan")

            if mode == "run":
                t0 = time.time()
                try:
                    hyp_raw = fn(img)
                except KeyboardInterrupt:
                    raise
                except Exception:
                    hyp_raw = ""
                t_ms = (time.time() - t0) * 1000.0
            else:  # mode == "read" (EasyOCR 사전 추출본 읽기)
                try:
                    hyp_raw = fn(img.stem)
                except Exception:
                    hyp_raw = ""
                # 시간은 times.csv 매핑 사용(없으면 NaN 유지)
                t_ms = easy_time_map.get(img.name, float("nan"))

            hyp = normalize(hyp_raw)
            c = cer(ref, hyp)
            w = wer(ref, hyp)

            per_rows.append({
                "engine": name,
                "file": img.name,
                "cer": round(c, 6),
                "wer": round(w, 6),
                "time_ms": (None if (t_ms != t_ms) else round(t_ms, 1))  # NaN -> None
            })

            total_cer += c
            total_wer += w
            if t_ms == t_ms:  # NaN이 아니면만 합산
                total_time += t_ms
            n_imgs += 1

        if n_imgs:
            avg_time = (total_time / n_imgs) if total_time > 0 else None
            summary.append({
                "engine": name,
                "num_images": n_imgs,
                "avg_cer": round(total_cer / n_imgs, 6),
                "avg_wer": round(total_wer / n_imgs, 6),
                "avg_time_ms": (None if avg_time is None else round(avg_time, 1)),
                "acc_char": round(1 - (total_cer / n_imgs), 6)
            })

    # 저장
    if per_rows:
        with (OUT_DIR / "per_image.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(per_rows[0].keys()))
            w.writeheader(); w.writerows(per_rows)

    if summary:
        # None(=시간 미제공)이 있으면 공란으로 출력되도록 문자열 처리
        for s in summary:
            if s["avg_time_ms"] is None:
                s["avg_time_ms"] = ""
        with (OUT_DIR / "summary.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
            w.writeheader(); w.writerows(summary)

    print("✅ Saved:", OUT_DIR / "summary.csv")

if __name__ == "__main__":
    main()
