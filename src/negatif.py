"""Hatasiz sablonlarla yanlis alarm olcumu ve arka plan (negatif) ornek hazirlama.
  python src/negatif.py olc models/best.pt   -> val goruntulerinin hatasiz sablonlarinda yanlis alarm
  python src/negatif.py hazirla 100          -> 100 egitim sablonunu arka plan ornegi olarak ekler
"""
import collections
import glob
import random
import shutil
import sys
from pathlib import Path

RAW = "data/raw/DeepPCB-master/PCBData"
DATA = Path("data/yolo")


def sablonlar():
    """{numara: sablon_yolu}, ornek: '00041016' -> .../00041016_temp.jpg"""
    return {Path(p).stem[:-5]: p for p in glob.glob(f"{RAW}/*/*/*_temp.jpg")}


def olc(model_yolu, conf=0.25):
    from ultralytics import YOLO
    sab = sablonlar()
    val = sorted(p.stem for p in (DATA / "images" / "val").glob("*.jpg"))
    yollar = [sab[s] for s in val if s in sab]
    m = YOLO(model_yolu)
    r = m.predict(yollar, conf=conf, verbose=False)
    sayac = collections.Counter(m.names[int(b.cls)] for x in r for b in x.boxes)
    kutulu = sum(1 for x in r if len(x.boxes))
    print(f"{len(yollar)} hatasiz sablon (val), {kutulu} tanesinde kutu bulundu, toplam {sum(sayac.values())} kutu")
    print(dict(sayac))


def hazirla(n):
    sab = sablonlar()
    egitim = sorted(p.stem for p in (DATA / "images" / "train").glob("*.jpg"))
    secilen = random.Random(42).sample([s for s in egitim if s in sab], n)
    img_dir = DATA / "images" / "neg"
    lab_dir = DATA / "labels" / "neg"
    img_dir.mkdir(parents=True, exist_ok=True)
    lab_dir.mkdir(parents=True, exist_ok=True)
    for s in secilen:
        shutil.copy(sab[s], img_dir / f"neg_{s}.jpg")
        (lab_dir / f"neg_{s}.txt").write_text("")
    yaml = (DATA / "data.yaml").read_text()
    yaml = yaml.replace("train: images/train", "train: [images/train, images/neg]")
    (DATA / "data_neg.yaml").write_text(yaml)
    print(f"{len(secilen)} arka plan ornegi eklendi, data_neg.yaml yazildi")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "olc":
        olc(sys.argv[2])
    elif len(sys.argv) >= 3 and sys.argv[1] == "hazirla":
        hazirla(int(sys.argv[2]))
    else:
        print(__doc__)