
from pathlib import Path
import base64

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from ultralytics import YOLO

from src.predict import preprocess, detect_tiled, yolo_fn, draw

ROOT = Path(__file__).resolve().parents[1]

# Yeni egitilmis model
MODEL_PATH = ROOT / "models" / "best_negatifli.pt"

app = FastAPI(title="PCB Defect Detection API")

# Model sunucu baslatilirken bir kez yuklenir.
model = YOLO(str(MODEL_PATH))


@app.get("/")
def home():
    return {"status": "ok", "message": "PCB API calisiyor"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()

    # Gonderilen fotografi OpenCV formatina cevir.
    img = cv2.imdecode(
        np.frombuffer(contents, np.uint8),
        cv2.IMREAD_COLOR
    )

    if img is None:
        raise HTTPException(status_code=400, detail="Gorsel okunamadi.")

    # Mevcut tahmin sistemimizi kullan.
    processed = preprocess(img)
    detections = detect_tiled(
        processed,
        yolo_fn(model, 0.3)
    )

    # Tespitleri fotograf uzerinde goster.
    result_img = draw(img, detections, model.names)

    success, encoded = cv2.imencode(
        ".jpg",
        result_img,
        [int(cv2.IMWRITE_JPEG_QUALITY), 90]
    )

    if not success:
        raise HTTPException(
            status_code=500,
            detail="Gorsel olusturulamadi."
        )

    image_base64 = base64.b64encode(encoded).decode("utf-8")

    results = []
    for x1, y1, x2, y2, score, class_id in detections:
        results.append({
            "class": model.names[int(class_id)],
            "confidence": round(float(score), 4),
            "box": [
                int(x1), int(y1), int(x2), int(y2)
            ]
        })

    return {
        "success": True,
        "total_defects": len(results),
        "detections": results,
        "image": image_base64
    }
