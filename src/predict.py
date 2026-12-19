"""Buyuk goruntuyu ortusmeli parcalara bolup YOLO calistirir, kutulari birlestirir.
Kullanim: python src/predict.py foto.jpg --model models/best.pt --conf 0.3
"""
import argparse
import cv2
import numpy as np

def preprocess(img, gray=True):
    """Egitimle ayni on isleme. DeepPCB gri ise gray=True birak."""
    if not gray:
        return img
    return cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)

def tile_starts(length, tile, stride):
    if length <= tile:
        return [0]
    s = list(range(0, length - tile + 1, stride))
    if s[-1] != length - tile:
        s.append(length - tile)
    return s

def iou(a, b):
    ix1, iy1, ix2, iy2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0

def nms(dets, thr=0.5):
    """dets: (x1,y1,x2,y2,skor,sinif). Ayni sinifta cok ortusenlerden en guvenlisi kalir."""
    keep = []
    for d in sorted(dets, key=lambda d: -d[4]):
        if all(d[5] != k[5] or iou(d, k) < thr for k in keep):
            keep.append(d)
    return keep

def detect_tiled(img, predict_fn, tile=640, overlap=0.2, nms_iou=0.5):
    h, w = img.shape[:2]
    stride = max(1, int(tile * (1 - overlap)))
    dets = []
    for y in tile_starts(h, tile, stride):
        for x in tile_starts(w, tile, stride):
            for x1, y1, x2, y2, s, c in predict_fn(img[y:y + tile, x:x + tile]):
                dets.append((x1 + x, y1 + y, x2 + x, y2 + y, s, c))   # parca -> tam goruntu
    return nms(dets, nms_iou)

def yolo_fn(model, conf):
    def fn(crop):
        r = model.predict(crop, conf=conf, imgsz=640, verbose=False)[0]
        return [(*b.xyxy[0].tolist(), float(b.conf[0]), int(b.cls[0])) for b in r.boxes]
    return fn

def draw(img, dets, names):
    out = img.copy()
    for x1, y1, x2, y2, s, c in dets:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, (0, 255, 0), 2)
        cv2.putText(out, f"{names[c]} {s:.2f}", (p1[0], max(p1[1] - 5, 12)), 0, 0.5, (0, 255, 0), 1)
    return out

if __name__ == "__main__":
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument("image"); ap.add_argument("--model", default="models/best.pt")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--scale", type=float, default=1.0)   # yol kalinligini egitime yaklastirmak icin
    ap.add_argument("--out", default="sonuc.jpg")
    a = ap.parse_args()
    model = YOLO(a.model)
    img = cv2.imread(a.image)
    if a.scale != 1.0:
        img = cv2.resize(img, None, fx=a.scale, fy=a.scale, interpolation=cv2.INTER_CUBIC)
    dets = detect_tiled(preprocess(img), yolo_fn(model, a.conf))
    cv2.imwrite(a.out, draw(img, dets, model.names))
    for d in dets:
        print(model.names[d[5]], round(d[4], 2), [int(v) for v in d[:4]])
    print(f"{len(dets)} hata bulundu -> {a.out}")
