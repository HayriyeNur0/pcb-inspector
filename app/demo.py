"""Web demo:
  python app/demo.py            -> bu bilgisayar + ayni Wi-Fi'deki telefon
  python app/demo.py --share    -> gecici herkese acik baglanti
"""
import os
import sys
sys.path.insert(0, "src")
import cv2
import gradio as gr
from ultralytics import YOLO
from predict import preprocess, detect_tiled, yolo_fn, draw

model = YOLO("models/best.pt")


def tara(rgb, conf, scale):
    if rgb is None:
        return None, "Lütfen bir PCB görüntüsü yükleyin."
    rgb = rgb[..., :3]  # alfa kanali varsa at
    img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    dets = detect_tiled(preprocess(img), yolo_fn(model, conf))
    sayac = {}
    for d in dets:
        ad = model.names[d[5]]
        sayac[ad] = sayac.get(ad, 0) + 1
    if not dets:
        ozet = "Hata bulunamadı."
    else:
        ozet = f"Toplam {len(dets)} hata: " + ", ".join(f"{k} {v}" for k, v in sorted(sayac.items()))
    return cv2.cvtColor(draw(img, dets, model.names), cv2.COLOR_BGR2RGB), ozet


ornek = "data/yolo/images/val/00041016.jpg"
ornekler = [[ornek, 0.3, 1.0]] if os.path.exists(ornek) else None

demo = gr.Interface(
    tara,
    [gr.Image(type="numpy", label="PCB görüntüsü"),
     gr.Slider(0.05, 0.9, 0.3, label="Güven eşiği"),
     gr.Slider(0.25, 3.0, 1.0, label="Ölçek")],
    [gr.Image(label="Sonuç"), gr.Textbox(label="Özet")],
    title="PCB Hata Tespiti (YOLOv8)",
    description="Bir PCB görüntüsü yükleyin; model hataların yerini, türünü ve güvenini gösterir. "
                "Bu bir ön değerlendirme aracıdır, kesin karar yerine geçmez.",
    examples=ornekler,
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", share="--share" in sys.argv)