import easyocr
reader = easyocr.Reader(
    ['ko','en'],
    download_enabled=False,
    model_storage_directory=r"E:/AIsecurity/easyocr_models",
    user_network_directory=r"E:/AIsecurity/easyocr_models",  # gen2.yaml 위치
    recog_network='gen2'  # 내장 아키텍처 사용
)
print("OK")
print(reader.readtext(r"E:/AIsecurity/sample30/A001.png", detail=1)[:3])
