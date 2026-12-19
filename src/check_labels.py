"""Etiket kutularini goruntu uzerine cizer. Kullanim: python src/check_labels.py data/yolo train"""
import sys, random, cv2
from pathlib import Path

NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]
def main(root="data/yolo", split="train", n=5):
    root = Path(root)
    imgs = list((root / "images" / split).glob("*.jpg"))
    for p in random.sample(imgs, min(n, len(imgs))):
        im = cv2.imread(str(p)); h, w = im.shape[:2]
        lab = root / "labels" / split / f"{p.stem}.txt"
        for l in lab.read_text().splitlines():
            if not l.strip():
                continue
            c, cx, cy, bw, bh = map(float, l.split())
            x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
            x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(im, NAMES[int(c)], (x1, max(y1 - 4, 12)), 0, 0.6, (0, 255, 0), 2)
        cv2.imwrite(f"check_{p.stem}.jpg", im)
        print("yazildi:", f"check_{p.stem}.jpg")

if __name__ == "__main__":
    main(*sys.argv[1:3])
