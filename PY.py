import torch, easyocr
print("cuda available:", torch.cuda.is_available(), "runtime:", torch.version.cuda)
reader = easyocr.Reader(['ko','en'], gpu=True)  # GPU 사용
print("easyocr OK (GPU)")