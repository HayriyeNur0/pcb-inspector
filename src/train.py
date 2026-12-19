"""Egitim. Ornek:
  python src/train.py --model yolov8n.pt   --name onceden_egitilmis
  python src/train.py --model yolov8n.yaml --name sifirdan --epochs 200
"""
import argparse
from ultralytics import YOLO

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="yolov8n.pt")   # .yaml = sifirdan, .pt = onceden egitilmis
ap.add_argument("--data", default="data/yolo/data.yaml")
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--imgsz", type=int, default=640)
ap.add_argument("--batch", type=int, default=16)
ap.add_argument("--name", default="pcb_v1")
a = ap.parse_args()

if __name__ == "__main__":
    YOLO(a.model).train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                         patience=30, flipud=0.5, fliplr=0.5, seed=0, name=a.name, workers=2)