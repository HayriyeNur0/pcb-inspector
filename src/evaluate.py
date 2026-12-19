"""Degerlendirme. Kullanim:
  python src/evaluate.py models/best.pt data/yolo/data.yaml        -> test seti (yalnizca en sonda, bir kez)
  python src/evaluate.py models/best.pt data/yolo/data.yaml val    -> dogrulama seti (denemek icin serbest)
"""
import sys
from ultralytics import YOLO


def f1(p, r):
    return 2 * p * r / (p + r) if (p + r) else 0.0


def main():
    model_path, data = sys.argv[1], sys.argv[2]
    split = sys.argv[3] if len(sys.argv) > 3 else "test"
    m = YOLO(model_path).val(data=data, split=split, imgsz=640, batch=8,
                             workers=2, name=f"degerlendirme_{split}")
    b = m.box
    print(f"[{split}] GENEL  P={b.mp:.3f}  R={b.mr:.3f}  F1={f1(b.mp, b.mr):.3f}  "
          f"mAP50={b.map50:.3f}  mAP50-95={b.map:.3f}")
    for i, c in enumerate(b.ap_class_index):
        p, r, ap50, ap = b.class_result(i)
        print(f"{m.names[int(c)]:10s} P={p:.3f}  R={r:.3f}  F1={f1(p, r):.3f}  AP50={ap50:.3f}")


if __name__ == "__main__":
    main()