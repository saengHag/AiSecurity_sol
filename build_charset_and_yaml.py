from pathlib import Path
import yaml

# === 설정 ===
GT_TRAIN = Path(r"E:/AIsecurity/ocr_data/train_gt.txt")
GT_VAL   = Path(r"E:/AIsecurity/ocr_data/val_gt.txt")
CHAR_TXT = Path(r"E:/AIsecurity/easyocr_models/character_string.txt")  # DTRB용 "문자열 1줄"
YAML_OUT = Path(r"E:/AIsecurity/easyocr_models/custom_koko.yaml")      # EasyOCR용 YAML
YAML_OUT.parent.mkdir(parents=True, exist_ok=True)

# === 문자셋 만들기 (라벨에 등장한 문자만) ===
seen = set()
chars = []

def add_from_gt(gt: Path):
    for line in gt.read_text(encoding="utf-8").splitlines():
        if "\t" not in line: 
            continue
        _, lab = line.split("\t", 1)
        for ch in lab:
            if ch not in seen:
                seen.add(ch); chars.append(ch)

add_from_gt(GT_TRAIN)
add_from_gt(GT_VAL)

# 공백은 꼭 포함되어야 함(없으면 삽입)
if " " not in seen:
    chars.insert(0, " ")

# DTRB는 --character에 "문자들을 붙인 1줄" 문자열을 받는 게 편함
char_string = "".join(chars)
CHAR_TXT.write_text(char_string, encoding="utf-8")

# === EasyOCR YAML (학습 아키텍처와 맞춰야 함) ===
cfg = {
    "model_type": "recognition",
    "network": "Attn",              # DTRB에서 --Prediction Attn
    "transformation": "TPS",        # --Transformation TPS
    "feature_extraction": "ResNet", # --FeatureExtraction ResNet
    "sequence_modeling": "BiLSTM",  # --SequenceModeling BiLSTM
    "imgH": 32,
    "imgW": 160,
    "input_channel": 1,
    "output_channel": 512,
    "hidden_size": 256,
    "case_sensitive": True,         # 대소문자 구분할거면 True
    "character_list": chars
}
with YAML_OUT.open("w", encoding="utf-8") as f:
    yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)

print(f"[OK] chars={len(chars)}")
print(f" - DTRB용 문자 문자열: {CHAR_TXT}")
print(f" - EasyOCR YAML:      {YAML_OUT}")
