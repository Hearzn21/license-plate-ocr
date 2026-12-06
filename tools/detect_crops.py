# -*- coding: utf-8 -*-
"""端到端第一步：yolov8n 车牌检测 -> 按预测框裁剪 -> 存盘（纯 torch 进程）。

用法:
    python tools/detect_crops.py
"""
import csv
from pathlib import Path

import cv2
from ultralytics import YOLO

DET = r"D:\cv\steel-defect-detection\runs\detect\runs\plate\weights\best.pt"
VAL_IMG = r"D:\datasets\CCPD-yolo\images\val"
OUT = r"D:\datasets\CCPD-e2e"


def main():
    out = Path(OUT)
    crops_dir = out / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(DET)
    rows = []
    imgs = sorted(Path(VAL_IMG).glob("*.jpg"))
    for img in imgs:
        r = model.predict(str(img), imgsz=640, conf=0.25, verbose=False)[0]
        name = img.stem + ".jpg"
        if r.boxes is None or not len(r.boxes):
            rows.append((img.name, ""))
            continue
        b = r.boxes[0]  # 最高置信度框
        x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
        im = cv2.imread(str(img))
        H, W = im.shape[:2]
        pad = int(0.15 * (y2 - y1))
        x1, y1 = max(0, x1 - pad), max(0, y1 - pad)
        x2, y2 = min(W, x2 + pad), min(H, y2 + pad)
        crop = im[y1:y2, x1:x2]
        h = 48
        w = max(8, int(crop.shape[1] * h / crop.shape[0]))
        crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC)
        cv2.imwrite(str(crops_dir / name), crop)
        rows.append((img.name, name))
    with open(out / "det_map.csv", "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["src_image", "crop_image"])
        wcsv.writerows(rows)
    print(f"检测裁剪完成: {len(rows)} 张 -> {crops_dir}")


if __name__ == "__main__":
    main()
