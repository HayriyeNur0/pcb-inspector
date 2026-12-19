"""DeepPCB etiketlerini YOLO formatina cevirir.
Kullanim: python src/convert_deeppcb.py data/raw/DeepPCB data/yolo
"""
import re, random, shutil, sys
from pathlib import Path
from PIL import Image

NAMES = ["open", "short", "mousebite", "spur", "copper", "pin-hole"]  # DeepPCB 1..6 -> YOLO 0..5

def stems_from(file):
    """trainval.txt / test.txt icindeki 8 haneli dosya numaralarini okur."""
    if not file or not file.exists():
        return None
    return {m.group(1) for l in file.read_text().splitlines()
            if (m := re.search(r"(\d{8})", l))}

def main(raw, out, seed=42):
    raw, out = Path(raw), Path(out)
    tests = {p.stem[:-5]: p for p in raw.rglob("*_test.jpg")}      # hatali goruntuler
    labels = {p.stem: p for p in raw.rglob("*.txt")
              if re.fullmatch(r"\d{8}", p.stem)}                    # etiket dosyalari
    stems = sorted(s for s in tests if s in labels)
    print(f"{len(stems)} goruntu-etiket cifti bulundu")
    if not stems:
        sys.exit("Cift bulunamadi: yol dogru mu?")

    tv = stems_from(next(iter(raw.rglob("trainval.txt")), None))
    te = stems_from(next(iter(raw.rglob("test.txt")), None))
    if tv and te:
        trainval = [s for s in stems if s in tv]
        test = [s for s in stems if s in te]
    else:  # liste dosyalari yoksa kendimiz boleriz
        random.Random(seed).shuffle(stems)
        k = int(len(stems) * 2 / 3)
        trainval, test = stems[:k], stems[k:]
    random.Random(seed).shuffle(trainval)
    nval = int(len(trainval) * 0.15)
    split = {"val": trainval[:nval], "train": trainval[nval:], "test": test}

    for name, items in split.items():
        (out / "images" / name).mkdir(parents=True, exist_ok=True)
        (out / "labels" / name).mkdir(parents=True, exist_ok=True)
        for s in items:
            img = tests[s]
            w, h = Image.open(img).size
            lines = []
            for row in labels[s].read_text().splitlines():
                p = [float(v) for v in re.split(r"[,\s]+", row.strip()) if v]
                if len(p) < 5 or int(p[4]) not in range(1, 7):
                    continue
                x1, y1, x2, y2, t = p[:5]
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                bw, bh = (x2 - x1) / w, (y2 - y1) / h
                lines.append(f"{int(t) - 1} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            shutil.copy(img, out / "images" / name / f"{s}.jpg")
            (out / "labels" / name / f"{s}.txt").write_text("\n".join(lines))
        print(name, len(items))

    yaml = (f"path: {out.resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
            f"test: images/test\nnames:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    (out / "data.yaml").write_text(yaml)
    print("data.yaml yazildi")

if __name__ == "__main__":
    main(*sys.argv[1:3])
