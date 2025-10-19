import subprocess, sys
from pathlib import Path

# 경로 설정
DTRB_DIR   = Path(r"E:/AIsecurity/DTRB")
TRAIN_LMDB = Path(r"E:/AIsecurity/lmdb/train")
VAL_LMDB   = Path(r"E:/AIsecurity/lmdb/val")
CHAR_TXT   = Path(r"E:/AIsecurity/easyocr_models/character_string.txt")
EXP_NAME   = "custom_koko_run1"

# 문자셋 로드 (한 줄 문자열)
CHARSET = CHAR_TXT.read_text(encoding="utf-8")

cmd = [
    sys.executable, str(DTRB_DIR/"main.py"),
    "--train_data", str(TRAIN_LMDB),
    "--valid_data", str(VAL_LMDB),
    "--Transformation", "TPS",
    "--FeatureExtraction", "ResNet",
    "--SequenceModeling", "BiLSTM",
    "--Prediction", "Attn",
    "--imgH", "32", "--imgW", "160",
    "--batch_size", "128", "--workers", "0",
    "--num_iter", "200000",
    "--character", CHARSET,
    "--adam", "--lr", "1e-3",
    "--exp_name", EXP_NAME
]

print(">>> Running:", " ".join(cmd[:10]), "...")
res = subprocess.run(cmd, cwd=str(DTRB_DIR))
if res.returncode != 0:
    raise SystemExit(res.returncode)

print("\n[OK] 학습 완료")
print(f" - 체크포인트 폴더: {DTRB_DIR/'saved_models'/EXP_NAME}")
