# -*- coding: utf-8 -*-
"""步骤1+3: 检测+裁剪 (torch) / 画框+文本。识别文本由 rec_crop.py 生成后二次运行补画。"""
import sys
from pathlib import Path

import cv2
from ultralytics import YOLO

DET = r"D:\cv\steel-defect-detection\runs\detect\runs\plate\weights\best.pt"
IMG = r"D:\datasets\CCPD-yolo\images\val"
OUT = Path("assets")
OUT.mkdir(exist_ok=True)

imgs = sorted(Path(IMG).glob("*.jpg"))
img_path = imgs[len(imgs) // 2]
model = YOLO(DET)
r = model.predict(str(img_path), imgsz=640, conf=0.25, verbose=False)[0]
frame = cv2.imread(str(img_path))

text_file = OUT / "_demo_text.txt"
best_text = text_file.read_text(encoding="utf-8").strip() if text_file.exists() else ""

if r.boxes is not None and len(r.boxes):
    b = r.boxes[0]
    x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
    conf = float(b.conf[0])
    pad = int(0.15 * (y2 - y1))
    crop = frame[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
    h = 48
    w = max(8, int(crop.shape[1] * h / crop.shape[0]))
    crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC)
    cv2.imwrite(str(OUT / "_demo_crop.jpg"), crop)
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
    label = f"{best_text} ({conf:.2f})" if best_text else f"plate ({conf:.2f})"
    cv2.putText(frame, label, (x1, max(0, y1 - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

cv2.imwrite(str(OUT / "plate_demo.jpg"), frame)
print("步骤1+3完成:", OUT / "plate_demo.jpg", "| 识别文本:", best_text or "(未识别, 待 rec_crop)")
