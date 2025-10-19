# pii_masking_ner.py — EasyOCR + KPF-BERT-NER 하이브리드 PII 마스킹
# 핵심:
#  - OCR 박스 + 정규식/주소토큰/라벨→값 링크(룰 기반)
#  - + KPF-BERT-NER(기본 활성화)로 이름/기관/주소 등 비정형 보완
#  - 라벨 박스 인라인/값 박스 모두에 NER 스팬을 반영하여 부분 마스킹
#
# 실행 예)
#   python pii_masking_ner.py "E:/AIsecurity/input_docs" --out "E:/AIsecurity/masked_outputs" \
#       --method box --lang ko,en --minconf 0.35 --pad 0.12 --ner-model "your-hf-model-or-local-path"
#
# ※ 기본값으로 NER 사용(on). 끄려면 --no-ner 지정.

from pathlib import Path
import re, os, time, json
from typing import List, Dict, Tuple, Optional
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFilter
import unicodedata

PILImage = Image

DEFAULT_OUTPUT_DIR = Path(r"E:/AIsecurity/masked_outputs")
DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EASYOCR_MODEL_DIR = os.environ.get("EASYOCR_MODEL_DIR", r"E:/AIsecurity/easyocr_models")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}

# ========================= 라벨/허용/패턴 =========================
PII_LABELS = [
    "성명","이름","대표자","영문명","별명","보호자",
    "주소","거소","현주소","도로명주소","지번주소","상세주소","우편번호","E-mail","이메일",
    "전화","연락처","휴대전화","핸드폰","팩스",
    "주민등록번호","주민번호","개인식별번호","여권번호","운전면허증","운전면허번호",
    "사업자등록번호","법인등록번호","사번","학번","회원ID","아이디","계좌","예금주",
    "신용카드","카드번호","유효기간","CVC","CVV",
    "사건번호","접수번호","비자번호","체류","이민","의무기록","의료기록","진단서","처방","진료","질병","장애","보험번호","보험청구",
    "주문번호","거래번호","청구서번호","프로젝트 코드",
    "상호","회사명","법인","법인명","주식회사"
]

NON_PII_LABELS = [
    "서식","서식 63","사업자등록 정정신고서","정정사유","정정 사유","정정항목",
    "사유","비고","첨부서류","사업장 현황","업태","종목","신고일","작성일","필수",
    "No.","페이지","용지","크기","주의","참고"
]

ALLOWLIST_PATTERNS = [
    re.compile(r"^서식\s*\d+"),
    re.compile(r"^No\.?\s*\w*$", re.IGNORECASE),
    re.compile(r"^\(?210x297mm"),
    re.compile(r"^p\d+$", re.IGNORECASE),
    re.compile(r"^(주의|참고|기재요령)"),
]

# ===== 회사명(법인표시) =====
ORG_PREFIX = re.compile(r"""^\s*(?:\(?\s*주\s*\)?|㈜|주\s*식\s*회\s*사|\(?\s*유\s*\)?|유\s*한\s*회\s*사|\(?\s*사\s*\)?|사\s*단\s*법\s*인|\(?\s*재\s*\)?|재\s*단\s*법\s*인)\s*[\u3131-\u318E\uAC00-\uD7A3A-Za-z0-9&·\-\.\s]+$""", re.X)
ORG_SUFFIX = re.compile(r"""^[\u3131-\u318E\uAC00-\uD7A3A-Za-z0-9&·\-\.\s]+\s*(?:\(?\s*주\s*\)?|㈜|주\s*식\s*회\s*사|\(?\s*유\s*\)?|유\s*한\s*회\s*사|\(?\s*사\s*\)?|사\s*단\s*법\s*인|\(?\s*재\s*\)?|재\s*단\s*법\s*인)\s*$""", re.X)
ORG_EN_SUFFIX = re.compile(r"""^[A-Za-z0-9&\-\.\s]+\s*(?:Co\.?\s*,?\s*Ltd\.?|Ltd\.?|Inc\.?|Corp\.?|LLC|LLP|GmbH|AG|S\.?A\.?|B\.?V\.?)\s*$""", re.X|re.I)
def is_corporate_name(text: str) -> bool:
    if not text: return False
    t = text.strip()
    return bool(ORG_PREFIX.match(t) or ORG_SUFFIX.match(t) or ORG_EN_SUFFIX.match(t))

# ===== 주소 토큰(행정구역) + 분할 =====
ADDR_TOKEN_PAT = re.compile(
    r"(?:[가-힣0-9\-]+특별자치도|[가-힣0-9\-]+특별자치시|"
    r"[가-힣0-9\-]+특별시|[가-힣0-9\-]+광역시|[가-힣0-9\-]+자치시|"
    r"[가-힣0-9\-]+시|[가-힣0-9\-]+군|[가-힣0-9\-]+구|"
    r"[가-힣0-9\-]+읍|[가-힣0-9\-]+면|[가-힣0-9\-]+동|[가-힣0-9\-]+리|"
    r"[가-힣0-9\-]+(?:\d+)?가)"
)
def extract_addr_tokens(text: str):
    if not text: return []
    out=[]
    for m in ADDR_TOKEN_PAT.finditer(text):
        tok = m.group(0)
        if tok.endswith(("특별시","광역시","자치시","도","특별자치도","특별자치시")): level="region"
        elif tok.endswith(("시","군","구")): level="city"
        else: level="local"
        out.append({"span": (m.start(), m.end()), "token": tok, "level": level})
    return out

# ===== 스팬 → 서브박스(가중 분할) =====
def _char_weight(ch: str) -> float:
    if ch.isspace(): return 0.6
    eaw = unicodedata.east_asian_width(ch)
    if eaw in ("F","W"): return 1.8     # 전각(한글/한자 등) 가중
    if ch in "-–—~·•": return 0.8
    return 1.0

def _build_cum_weights(text: str):
    acc=[0.0]
    for c in text:
        acc.append(acc[-1]+_char_weight(c))
    return acc

def split_box_h_by_spans_weighted(box, text: str, spans: List[Tuple[int,int]]):
    if not spans: return []
    l,t,r,b = box
    width = max(1, r-l)
    acc = _build_cum_weights(text)
    total = max(1e-6, acc[-1])
    out=[]
    for s,e in spans:
        s=max(0,min(s,len(text))); e=max(s,min(e,len(text)))
        rs, re = acc[s]/total, acc[e]/total
        x1 = int(l + width*rs); x2 = int(l + width*re)
        pad = max(1, int(0.01*width))
        x1 = max(l, x1 - pad); x2 = min(r, max(x1+2, x2 + pad))
        out.append([x1,t,x2,b])
    return out

# ===== 포맷 패턴 =====
DASH = r"[‐-‒–—―\-~∼〜]"
PAT_STRICT = {
    "EMAIL": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "PHONE": re.compile(rf"(?:\+?82\s*{DASH}?\s*)?\(?0\d{{1,3}}\)?(?:\s*{DASH}?\s*\d{{2,4}}){{2,3}}"),
    "KOREAN_RRN_6_6": re.compile(r"\b\d{6}[- ]?\d{6}\b"),
    "US_SSN": re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
    "KR_DRIVER": re.compile(r"\b\d{2}[- ]?\d{2}[- ]?\d{6}[- ]?\d{2}\b"),
    "PASSPORT_GENERIC": re.compile(r"\b[A-Z]{1,2}\d{7,8}\b"),
    "BIZ_REG_NO": re.compile(r"\b\d{3}[- ]?\d{2}[- ]?\d{5}\b"),
    "CREDIT_CARD": re.compile(r"\b(?:\d{4}[-\s]?){3}\d{4}\b"),
    "CARD_EXP": re.compile(r"\b(0[1-9]|1[0-2])[/\-](?:\d{2}|\d{4})\b"),
    "IBAN": re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b"),
    "SWIFT": re.compile(r"\b[A-Z]{6}[A-Z0-9]{2}([A-Z0-9]{3})?\b"),
    "CASE_NO_SIMPLE": re.compile(r"\b\d{2,4}[-/]\d{1,6}\b"),
    "NAME_SIMPLE": re.compile(r"^[가-힣]{2,4}$|^[A-Z][a-z]+(?:\s[A-Z][a-z]+)+$"),
    "ADDR_SIMPLE": re.compile(r"[가-힣0-9\-]{1,20}(로|길)\s*\d{1,4}(?:-\d{1,4})?")
}
PAT_CTX = {
    "ADDRESS_KR": re.compile(r"(?:(시|도|군|구|읍|면|동|리).*){2,}|[가-힣0-9\-]{1,20}(로|길)\s*\d{1,4}(-\d{1,4})?(번지|번|호)?"),
    "NAME_KR": re.compile(r"^[가-힣]{2,4}$"),
    "NAME_EN": re.compile(r"^[A-Z][a-z]+(?:\s[A-Z][a-z]+)+$"),
    "ORG_ID": re.compile(r"\b[A-Za-z0-9][A-Za-z0-9._\-]{3,}\b"),
    "ORDER_TXN": re.compile(r"\b[A-Z]{2,5}[-/]?\d{4,}\b|\b\d{6,}\b"),
    "DOB": re.compile(r"\b(19|20)?\d{2}[-./](0[1-9]|1[0-2])[-./](0[1-9]|[12]\d|3[01])\b|\b(0[1-9]|1[0-2])[-./](0[1-9]|[12]\d|3[01])[-./](\d{2}|\d{4})\b"),
    "MED_HEALTH_ID": re.compile(r"\b[A-Z]{1,3}\d{3,}|\d{6,}\b"),
    "ZIP_KR": re.compile(r"\b\d{5}\b"),
    "CVC_CVV": re.compile(r"\b\d{3,4}\b"),
    "LONG_DIGITS": re.compile(r"\b\d{6,}\b"),
}
DIGIT_LABEL_KEYWORDS = ["주문","거래","청구","사건","접수","계좌","카드","등록","고유","식별","회원","사번","학번","송장","인보이스","허가","면허","여권","비자","주민등록"]

PHONE_FALLBACK_MIN, PHONE_FALLBACK_MAX = 9, 12
def looks_like_phone_fallback(text: str) -> bool:
    digits = re.sub(r"\D", "", text or "")
    if not digits: return False
    if len(digits) == 12 and PAT_STRICT["KOREAN_RRN_6_6"].search(text or ""): return False
    return PHONE_FALLBACK_MIN <= len(digits) <= PHONE_FALLBACK_MAX and (digits.startswith("0") or digits.startswith("82"))

def is_allowlisted(text: str) -> bool:
    t = (text or "").strip()
    return any(pat.search(t) for pat in ALLOWLIST_PATTERNS)

def pil_from_cv(cv_img: np.ndarray) -> PILImage:
    if cv_img.ndim == 2: return PILImage.fromarray(cv_img).convert("RGB")
    return PILImage.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))

def pad_bbox(poly, pad_ratio, w, h):
    xs=[p[0] for p in poly]; ys=[p[1] for p in poly]
    l,r=max(0,int(min(xs))),min(w,int(max(xs)))
    t,b=max(0,int(min(ys))),min(h,int(max(ys)))
    pw=int((r-l)*pad_ratio); ph=int((b-t)*pad_ratio)
    return [max(0,l-pw), max(0,t-ph), min(w,r+pw), min(h,b+ph)]

def area(b): return max(0,b[2]-b[0]) * max(0,b[3]-b[1])

def iou(a,b):
    xl=max(a[0],b[0]); yt=max(a[1],b[1]); xr=min(a[2],b[2]); yb=min(a[3],b[3])
    iw,ih=max(0,xr-xl),max(0,yb-yt); inter=iw*ih
    if inter==0: return 0.0
    area_sum=(a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])
    return inter/(area_sum-inter+1e-6)

def merge_boxes(boxes, thr=0.05):
    out=[]
    for b in boxes:
        merged=False
        for i, ob in enumerate(out):
            same_line = abs(((b[1]+b[3])//2) - ((ob[1]+ob[3])//2)) <= 12
            if iou(b,ob)>thr or (same_line and not (b[2]<ob[0] or b[0]>ob[2])):
                out[i] = [min(ob[0],b[0]), min(ob[1],b[1]), max(ob[2],b[2]), max(ob[3],b[3])]
                merged=True; break
        if not merged: out.append(b)
    return out

def preprocess(img_bgr, scale=1.6, clahe=True, binarize=True, thicken=True):
    h,w=img_bgr.shape[:2]
    if scale!=1.0:
        img_bgr=cv2.resize(img_bgr,(int(w*scale),int(h*scale)),interpolation=cv2.INTER_LINEAR)
    if clahe:
        lab=cv2.cvtColor(img_bgr,cv2.COLOR_BGR2LAB); l,a,b=cv2.split(lab)
        c=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)); l2=c.apply(l)
        img_bgr=cv2.cvtColor(cv2.merge([l2,a,b]),cv2.COLOR_LAB2BGR)
    gray=cv2.cvtColor(img_bgr,cv2.COLOR_BGR2GRAY)
    if binarize:
        gray=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,31,9)
    if thicken:
        gray=cv2.dilate(gray,np.ones((1,1),np.uint8),iterations=1)
    return gray

def same_line(b1,b2,tol):
    cy1=(b1[1]+b1[3])//2; cy2=(b2[1]+b2[3])//2 if isinstance(b2, dict) else (b2[1]+b2[3])//2
    return abs(cy1-cy2) <= tol

def horiz_to_right(L, V, margin=8): return V[0] > L[2]-margin

def vertical_below(L, V, max_gap, min_x_overlap_ratio=0.4):
    below = (V[1] >= L[3]) and (V[1]-L[3] <= max_gap)
    x_overlap = max(0, min(L[2], V[2]) - max(L[0], V[0]))
    overlap_ratio = x_overlap / max(1, min(L[2]-L[0], V[2]-V[0]))
    return below and (overlap_ratio >= min_x_overlap_ratio)

def distance(L, V):
    cx1=(L[0]+L[2])/2; cy1=(L[1]+L[3])/2
    cx2=(V[0]+V[2])/2; cy2=(V[1]+V[3])/2
    return ((cx1-cx2)**2 + (cy1-cy2)**2) ** 0.5

# ========================= EasyOCR =========================
def init_reader(langs: List[str]):
    try:
        import torch
        use_gpu = torch.cuda.is_available()
        dev = torch.cuda.get_device_name(0) if use_gpu else "cpu"
    except Exception:
        use_gpu, dev = False, "cpu"
    print(f"[INFO] EasyOCR -> gpu={use_gpu}, device={dev}, model_dir={EASYOCR_MODEL_DIR}")
    import easyocr
    os.makedirs(EASYOCR_MODEL_DIR, exist_ok=True)
    return easyocr.Reader(langs, gpu=use_gpu,
                          model_storage_directory=EASYOCR_MODEL_DIR,
                          download_enabled=True)

def mask_box(pil_img, box, method="box", blur_radius=12, token="[MASK]"):
    l, t, r, b = box
    draw = ImageDraw.Draw(pil_img)
    if method == "box":
        draw.rectangle([l, t, r, b], fill="black")
    elif method == "blur":
        region = pil_img.crop((l, t, r, b)).filter(ImageFilter.GaussianBlur(blur_radius))
        pil_img.paste(region, (l, t, r, b))
    else:
        draw.rectangle([l, t, r, b], fill="white")
        draw.text((l + 4, t + 4), token, fill="black")

# ========================= NER(HF pipeline) =========================
def init_ner(model_id: str):
    """HuggingFace token-classification 파이프라인 초기화. 실패 시 None 반환."""
    try:
        from transformers import pipeline
        print(f"[INFO] Loading NER model: {model_id}")
        nlp = pipeline("token-classification", model=model_id, aggregation_strategy="simple")
        return nlp
    except Exception as e:
        print("[WARN] NER init failed, fallback to rules only:", e)
        return None

# 태그 매핑
NER_TAG2CAT = {
    "PER": "NAME",
    "PERSON": "NAME",
    "ORG": "ORG",
    "ORGANIZATION": "ORG",
    "LOC": "ADDRESS",
    "LOCATION": "ADDRESS",
    "POH": "RRN",      # 주민/개인 식별(모델별 지원 여부 상이)
    "DATE": "DOB",     # 필요 시 사용
}

def run_ner(nlp, text: str):
    """NER 결과를 [ {start, end, label, text} ... ] 표준 형태로 반환"""
    if nlp is None or not text: return []
    try:
        outs = nlp(text)
        spans=[]
        for o in outs:
            label = str(o.get("entity_group") or o.get("entity") or "")
            spans.append({
                "start": int(o["start"]),
                "end": int(o["end"]),
                "label": label,
                "text": text[int(o["start"]):int(o["end"])]
            })
        return spans
    except Exception:
        return []

# ========================= 분류기(정규식/컨텍스트) =========================
def classify_strict(text:str)->List[str]:
    if is_allowlisted(text): return []
    hits=[]
    for key in ["KOREAN_RRN_6_6","EMAIL","CREDIT_CARD","BIZ_REG_NO","IBAN","SWIFT","US_SSN","KR_DRIVER","CARD_EXP","CASE_NO_SIMPLE"]:
        if PAT_STRICT[key].search(text): hits.append(key)
    if PAT_STRICT["PHONE"].search(text) or looks_like_phone_fallback(text): hits.append("PHONE")
    if PAT_STRICT["NAME_SIMPLE"].search(text): hits.append("NAME_SIMPLE")
    if PAT_STRICT["ADDR_SIMPLE"].search(text): hits.append("ADDR_SIMPLE")
    if is_corporate_name(text): hits.append("ORG_CORP")
    if extract_addr_tokens(text): hits.append("ADDR_TOKEN")
    return hits

def classify_ctx(text:str)->List[str]:
    if is_allowlisted(text): return []
    return [k for k,pat in PAT_CTX.items() if pat.search(text)]

def pick_value_candidates(L, values, line_tol, below_gap):
    cands=[]
    for V in values:
        if same_line(L["box"], V["box"], line_tol) and horiz_to_right(L["box"], V["box"]):
            cands.append(("right", V))
        elif vertical_below(L["box"], V["box"], below_gap):
            cands.append(("below", V))
    cands.sort(key=lambda x: distance(L["box"], x[1]["box"]))
    return cands

def _find_spans(text: str, regex_list: List[re.Pattern]):
    spans=[]
    for rgx in regex_list:
        for m in rgx.finditer(text):
            spans.append((m.start(), m.end(), rgx.pattern))
    return spans

def _inline_regexes_for_label(label_text: str) -> List[re.Pattern]:
    base=[PAT_STRICT["PHONE"],PAT_STRICT["EMAIL"],PAT_STRICT["KOREAN_RRN_6_6"],PAT_STRICT["CREDIT_CARD"],PAT_STRICT["CARD_EXP"],PAT_STRICT["BIZ_REG_NO"]]
    lt=(label_text or "")
    if ("주민등록" in lt) or ("주민번호" in lt) or ("개인식별" in lt):
        base.append(re.compile(r"\b\d{6,}\b"))
    if "우편번호" in lt:
        base.append(PAT_CTX["ZIP_KR"])
    if any(k in lt for k in DIGIT_LABEL_KEYWORDS):
        base += [PAT_CTX["LONG_DIGITS"], PAT_STRICT["CASE_NO_SIMPLE"]]
    return base

# ========================= 메인 처리 =========================
def process_image(path: Path, reader, out_path: Path, mask_method="box",
                  min_conf=0.4, pad_ratio=0.16, min_box_area=160,
                  nlp_ner=None) -> Dict:
    t0=time.time()
    img=cv2.imread(str(path))
    if img is None: raise FileNotFoundError(str(path))
    prep=preprocess(img)
    pil=pil_from_cv(prep); W,H=pil.size

    results=reader.readtext(np.array(pil), detail=1, decoder='greedy', beamWidth=5,
                            mag_ratio=1.3, contrast_ths=0.05, adjust_contrast=0.7,
                            text_threshold=0.6, low_text=0.3, link_threshold=0.3)

    entries=[]
    for poly,text,conf in results:
        if not text or conf<min_conf: continue
        box=pad_bbox(poly,pad_ratio,W,H)
        if area(box) < min_box_area: continue
        entries.append({"box":box,"text":text.strip(),"conf":float(conf)})

    # 라벨/값 분리
    label_boxes=[]; value_boxes=[]
    for e in entries:
        t=e["text"]
        if any(lbl in t for lbl in PII_LABELS) or any(lbl in t for lbl in NON_PII_LABELS):
            label_boxes.append(e)
        else:
            value_boxes.append(e)

    mask_boxes=[]; report=[]

    # (A) 포맷 기반 — 라벨 없이도
    for e in value_boxes:
        hits = classify_strict(e["text"])
        if not hits: continue

        if "ADDR_TOKEN" in hits:
            toks = extract_addr_tokens(e["text"]); spans=[t["span"] for t in toks]
            sub_boxes = split_box_h_by_spans_weighted(e["box"], e["text"], spans)
            for (sb, tok) in zip(sub_boxes, toks):
                mask_boxes.append(sb)
                report.append({"why":"regex_addr_token","labels":["ADDR_TOKEN"],"text":tok["token"],"level":tok["level"],"parent_text":e["text"],"box":sb,"conf":e["conf"]})
            continue

        mask_boxes.append(e["box"])
        report.append({"why":"regex_strict","labels":hits,"text":e["text"],"box":e["box"],"conf":e["conf"]})

    # (A2) NER 기반 — value 박스 보완
    if nlp_ner is not None:
        already = set(tuple(b) for b in mask_boxes)
        for e in value_boxes:
            if tuple(e["box"]) in already:  # 이미 전체 박스 처리된 경우 스킵
                continue
            if is_allowlisted(e["text"]):
                continue
            spans = run_ner(nlp_ner, e["text"])
            picks=[]
            for sp in spans:
                tag = sp["label"].upper()
                cat = NER_TAG2CAT.get(tag)
                if cat in {"NAME","ORG","ADDRESS"}:
                    picks.append((sp["start"], sp["end"], tag))
            # 주소 토큰화와 결합: NER이 ADDRESS를 준 텍스트 내부에서 토큰 분할
            if picks:
                # 우선 NER 스팬을 서브박스로
                sub_boxes = split_box_h_by_spans_weighted(e["box"], e["text"], [(s,e2) for s,e2,_ in picks])
                for (sb, sp) in zip(sub_boxes, picks):
                    frag = e["text"][sp[0]:sp[1]]
                    toks = extract_addr_tokens(frag)
                    if toks:
                        # NER 스팬 내부를 주소 토큰으로 재분할
                        inner_spans=[(sp[0]+t["span"][0], sp[0]+t["span"][1]) for t in toks]
                        inner_boxes = split_box_h_by_spans_weighted(e["box"], e["text"], inner_spans)
                        for ib, tok in zip(inner_boxes, toks):
                            mask_boxes.append(ib)
                            report.append({"why":"ner_addr_token","ner_label":sp[2],"text":tok["token"],"parent_text":e["text"],"box":ib,"conf":e["conf"]})
                    else:
                        mask_boxes.append(sb)
                        report.append({"why":"ner_value","ner_label":sp[2],"text":frag,"box":sb,"conf":e["conf"]})

    # (A') 라벨·값 한 박스 인라인 스팬(정규식)
    for L in label_boxes:
        txt=L["text"]
        spans=_find_spans(txt,_inline_regexes_for_label(txt))
        toks=extract_addr_tokens(txt)
        if toks: spans.extend([t["span"]+("ADDR_TOKEN",) for t in toks])
        if spans:
            sub_boxes=split_box_h_by_spans_weighted(L["box"], txt, [(s,e) for (s,e,_) in spans])
            for (sb,sp) in zip(sub_boxes,spans):
                s,e2,tag=sp; frag=txt[s:e2]
                mask_boxes.append(sb)
                report.append({"why":"inline_value_from_label","label":L["text"],"text":frag,"tag":tag,"box":sb,"conf":L["conf"]})

    # (A'2) 라벨 박스 인라인 NER 보완
    if nlp_ner is not None:
        for L in label_boxes:
            if is_allowlisted(L["text"]): 
                continue
            spans = run_ner(nlp_ner, L["text"])
            picks=[]
            for sp in spans:
                tag = sp["label"].upper()
                cat = NER_TAG2CAT.get(tag)
                if cat in {"NAME","ORG","ADDRESS"}:
                    picks.append((sp["start"], sp["end"], tag))
            if picks:
                sub_boxes = split_box_h_by_spans_weighted(L["box"], L["text"], [(s,e) for s,e,_ in picks])
                for (sb, sp) in zip(sub_boxes, picks):
                    frag = L["text"][sp[0]:sp[1]]
                    toks = extract_addr_tokens(frag)
                    if toks:
                        inner_spans=[(sp[0]+t["span"][0], sp[0]+t["span"][1]) for t in toks]
                        inner_boxes = split_box_h_by_spans_weighted(L["box"], L["text"], inner_spans)
                        for ib, tok in zip(inner_boxes, toks):
                            mask_boxes.append(ib)
                            report.append({"why":"ner_inline_addr_token","label":L["text"],"ner_label":sp[2],"text":tok["token"],"box":ib,"conf":L["conf"]})
                    else:
                        mask_boxes.append(sb)
                        report.append({"why":"ner_inline_label","label":L["text"],"ner_label":sp[2],"text":frag,"box":sb,"conf":L["conf"]})

    # (B) 라벨-값 링크
    line_tol = max(12, int(0.03*H))
    below_gap = int(0.12*H)
    for L in label_boxes:
        Ltxt=L["text"]
        is_pii = any(lbl in Ltxt for lbl in PII_LABELS)
        is_non = any(lbl in Ltxt for lbl in NON_PII_LABELS)

        cands=pick_value_candidates(L, value_boxes, line_tol, below_gap)
        if not cands: continue

        picked: List[Dict] = []

        # 1) 주민등록번호
        if "주민등록번호" in Ltxt or "주민번호" in Ltxt or "개인식별번호" in Ltxt:
            for _,V in cands:
                if PAT_STRICT["KOREAN_RRN_6_6"].search(V["text"]): picked.append(V); break
            if not picked:
                Vbest=min(cands,key=lambda x: distance(L["box"],x[1]["box"]))[1]
                if sum(c.isdigit() for c in Vbest["text"])>=6: picked.append(Vbest)

        # 2) 이름
        elif any(k in Ltxt for k in ["성명","이름","대표자","영문명","별명"]):
            for _,V in cands:
                if PAT_CTX["NAME_KR"].search(V["text"]) or PAT_CTX["NAME_EN"].search(V["text"]): picked.append(V); break
            if not picked: picked.append(min(cands,key=lambda x: distance(L["box"],x[1]["box"]))[1])

        # 3) 주소 — 다중 후보 처리
        elif any(k in Ltxt for k in ["주소","거소","현주소","도로명주소","지번주소","상세주소"]):
            matched_any=False
            for _, V in cands:
                toklist = extract_addr_tokens(V["text"])
                if toklist or PAT_CTX["ADDRESS_KR"].search(V["text"]) or PAT_STRICT["ADDR_SIMPLE"].search(V["text"]):
                    matched_any=True
                    if toklist:
                        spans=[t["span"] for t in toklist]
                        sub_boxes=split_box_h_by_spans_weighted(V["box"], V["text"], spans)
                        for (sb, tok) in zip(sub_boxes, toklist):
                            mask_boxes.append(sb)
                            report.append({"why":"label_link_addr_token","label":Ltxt,"text":tok["token"],"level":tok["level"],"parent_text":V["text"],"box":sb,"conf":V["conf"]})
                    else:
                        mask_boxes.append(V["box"])
                        report.append({"why":"label_link_addr","label":Ltxt,"text":V["text"],"box":V["box"],"conf":V["conf"]})
            if not matched_any:
                picked.append(min(cands,key=lambda x: distance(L["box"],x[1]["box"]))[1])

        # 4) 전화
        elif any(k in Ltxt for k in ["전화","연락처","휴대전화","핸드폰","팩스"]):
            for _,V in cands:
                if PAT_STRICT["PHONE"].search(V["text"]) or looks_like_phone_fallback(V["text"]): picked.append(V); break
            if not picked: picked.append(min(cands,key=lambda x: distance(L["box"],x[1]["box"]))[1])

        # 5) 이메일
        elif any(k in Ltxt for k in ["E-mail","이메일"]):
            for _,V in cands:
                if PAT_STRICT["EMAIL"].search(V["text"]): picked.append(V); break
            if not picked: picked.append(min(cands,key=lambda x: distance(L["box"],x[1]["box"]))[1])

        # 6) 계좌
        elif any(k in Ltxt for k in ["계좌","예금주"]):
            for _,V in cands:
                if PAT_CTX["LONG_DIGITS"].search(V["text"]): picked.append(V); break
            if not picked: picked.append(min(cands,key=lambda x: distance(L["box"],x[1]["box"]))[1])

        # 7) 카드
        elif any(k in Ltxt for k in ["신용카드","카드번호","유효기간","CVC","CVV"]):
            for _,V in cands:
                if PAT_STRICT["CREDIT_CARD"].search(V["text"]) or PAT_STRICT["CARD_EXP"].search(V["text"]) or PAT_CTX["CVC_CVV"].search(V["text"]): picked.append(V); break
            if not picked: picked.append(min(cands,key=lambda x: distance(L["box"],x[1]["box"]))[1])

        # 8) ORG
        elif any(k in Ltxt for k in ["상호","회사명","법인","법인명","주식회사"]):
            chosen=None
            for _,V in cands:
                if is_corporate_name(V["text"]): chosen=V; break
            picked.append(chosen or min(cands,key=lambda x: distance(L["box"],x[1]["box"]))[1])

        # 9) 숫자성
        elif any(k in Ltxt for k in DIGIT_LABEL_KEYWORDS):
            for _,V in cands:
                if PAT_CTX["ORDER_TXN"].search(V["text"]) or PAT_STRICT["CASE_NO_SIMPLE"].search(V["text"]): picked.append(V); break
            if not picked:
                Vbest=min(cands,key=lambda x: distance(L["box"],x[1]["box"]))[1]
                if sum(c.isdigit() for c in Vbest["text"])>=6: picked.append(Vbest)

        # 10) 기타
        elif is_pii:
            picked.append(min(cands,key=lambda x: distance(L["box"],x[1]["box"]))[1])
        elif is_non:
            for _,V in cands:
                if classify_ctx(V["text"]): picked.append(V); break

        for V in picked:
            mask_boxes.append(V["box"])
            report.append({"why":"label_link","label":Ltxt,"text":V["text"] ,"box":V["box"],"conf":V["conf"]})

    # (C) 콜론/‘번호’ 규칙
    for L in entries:
        t=L["text"]
        if (":" in t or "번호" in t) and any(k in t for k in DIGIT_LABEL_KEYWORDS):
            cands=pick_value_candidates(L, value_boxes, line_tol, below_gap)
            for _,V in cands[:1]:
                if sum(c.isdigit() for c in V["text"])>=6:
                    mask_boxes.append(V["box"])
                    report.append({"why":"colon_digits","label":t,"text":V["text"]})

    # 병합/출력
    mask_boxes = merge_boxes(mask_boxes, thr=0.05)
    out_img = pil.copy()
    for b in mask_boxes: mask_box(out_img, b, method=mask_method, blur_radius=12)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(str(out_path))
    elapsed = time.time()-t0

    rep={"file":str(path),"output":str(out_path),"detections":report,"masked_boxes":mask_boxes,"elapsed_sec":round(elapsed,3)}
    with open(out_path.with_suffix(out_path.suffix+".report.jsonl"),"w",encoding="utf-8") as f:
        f.write(json.dumps(rep,ensure_ascii=False)+"\n")
    return rep

def process_path(input_path: Path, reader, out_root: Path, mask_method="box", min_conf=0.4, pad_ratio=0.16, min_box_area=160,
                 nlp_ner=None):
    reps=[]
    if input_path.is_file():
        if input_path.suffix.lower() in IMAGE_EXTS:
            out_file=out_root/(input_path.stem+"_masked"+input_path.suffix)
            reps.append(process_image(input_path, reader, out_file, mask_method, min_conf, pad_ratio, min_box_area, nlp_ner=nlp_ner))
    elif input_path.is_dir():
        for p in sorted(input_path.glob("*")):
            if p.suffix.lower() in IMAGE_EXTS:
                out_file=out_root/(p.stem+"_masked"+p.suffix)
                reps.append(process_image(p, reader, out_file, mask_method, min_conf, pad_ratio, min_box_area, nlp_ner=nlp_ner))
    else:
        raise FileNotFoundError(str(input_path))
    return reps

def main():
    import argparse
    parser=argparse.ArgumentParser(description="PII masking (EasyOCR + KPF-BERT-NER hybrid)")
    parser.add_argument("input",type=str)
    parser.add_argument("--out",type=str,default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--method",type=str,choices=["box","blur","token"],default="box")
    parser.add_argument("--lang",type=str,default="ko,en")
    parser.add_argument("--minconf",type=float,default=0.4)
    parser.add_argument("--pad",type=float,default=0.16)
    parser.add_argument("--minbox",type=int,default=160)
    # NER 옵션: 기본 ON, 끄려면 --no-ner
    parser.add_argument("--ner-model",type=str,default="kpf-bert-ner", help="HuggingFace model id or local path")
    parser.add_argument("--no-ner",action="store_true",help="Disable NER (rules only)")
    args=parser.parse_args()

    langs=[s.strip() for s in args.lang.split(",") if s.strip()]
    reader=init_reader(langs)

    nlp_ner=None
    if not args.no_ner:
        nlp_ner = init_ner(args.ner_model)

    total=time.time()
    reps=process_path(Path(args.input), reader, Path(args.out),
                      mask_method=args.method, min_conf=args.minconf,
                      pad_ratio=args.pad, min_box_area=args.minbox,
                      nlp_ner=nlp_ner)
    print("\n----- 처리 완료 -----")
    for r in reps:
        print(f"{r['file']} | detections:{len(r['detections'])} | time:{r['elapsed_sec']}s -> {r['output']}")
    print(f"\n총 처리 시간: {time.time()-total:.2f}초")

if __name__=="__main__":
    main()
