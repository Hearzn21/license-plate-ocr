# -*- coding: utf-8 -*-
"""车牌识别基线评估：检测器检出车牌 -> RapidOCR 逐框识别 -> 与 GT 文本对比。

用法:
    python tools/eval_plate_rec.py --det runs/detect/runs/plate/weights/best.pt --gt D:/datasets/CCPD-yolo/val_plates.csv
指标:
    - 精确匹配准确率（去空格/省份缩写归一化前）
    - 字符级准确率（逐字符对齐, 简单 LCS 近似）
"""
import argparse
import csv
import time
from pathlib import Path

import cv2
from rapidocr_onnxruntime import RapidOCR
from ultralytics import YOLO

PROVINCE_MAP = {
    "皖": "皖", "沪": "沪", "津": "津", "渝": "渝", "冀": "冀", "晋": "晋",
    "蒙": "蒙", "辽": "辽", "吉": "吉", "黑": "黑", "苏": "苏", "浙": "浙",
    "京": "京", "闽": "闽", "赣": "赣", "鲁": "鲁", "豫": "豫", "鄂": "鄂",
    "湘": "湘", "粤": "粤", "桂": "桂", "琼": "琼", "川": "川", "贵": "贵",
    "云": "云", "藏": "藏", "陕": "陕", "甘": "甘", "青": "青", "宁": "宁",
    "新": "新",
}


def norm(text):
    return "".join(ch for ch in text if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")


def char_acc(a, b):
    """简单字符准确率: 1 - 编辑距离/max(len)。"""
    la, lb = len(a), len(b)
    if max(la, lb) == 0:
        return 1.0
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                           dp[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
    return 1 - dp[la][lb] / max(la, lb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default=r"D:\cv\steel-defect-detection\runs\detect\runs\plate\weights\best.pt")
    ap.add_argument("--gt", default=r"D:\datasets\CCPD-yolo\val_plates.csv")
    ap.add_argument("--img-dir", default=r"D:\datasets\CCPD-yolo\images\val")
    args = ap.parse_args()

    model = YOLO(args.det)
    engine = RapidOCR()

    rows = list(csv.reader(open(args.gt, encoding="utf-8")))
    header, data = rows[0], rows[1:]
    total = exact = 0
    char_sum = 0.0
    examples = []
    t0 = time.perf_counter()
    for image, gt_plate in data:
        img_path = Path(args.img_dir) / image
        if not img_path.exists():
            continue
        total += 1
        r = model.predict(str(img_path), imgsz=640, conf=0.25, verbose=False)[0]
        pred_text = ""
        if r.boxes is not None and len(r.boxes):
            best_box = None
            best_conf = -1
            for b in r.boxes:
                if float(b.conf[0]) > best_conf:
                    best_conf = float(b.conf[0])
                    best_box = b.xyxy[0].tolist()
            x1, y1, x2, y2 = [int(v) for v in best_box]
            img = cv2.imread(str(img_path))
            crop = img[max(0, y1):y2, max(0, x1):x2]
            if crop.size:
                result, _ = engine(crop)
                if result:
                    texts = sorted(result, key=lambda t: -float(t[2]))
                    pred_text = texts[0][1]
        gt_n, pred_n = norm(gt_plate), norm(pred_text)
        ok = pred_n == gt_n
        exact += int(ok)
        ca = char_acc(pred_n, gt_n)
        char_sum += ca
        if len(examples) < 8:
            examples.append((image, gt_plate, pred_text, ok, ca))

    dt = time.perf_counter() - t0
    exact_acc = exact / total if total else 0
    char_avg = char_sum / total if total else 0
    lines = [
        "# 车牌识别基线评估（YOLOv8n 检测 + RapidOCR 识别）",
        "",
        f"- 测试集：{total} 张",
        f"- 精确匹配准确率：{exact_acc:.1%}（{exact}/{total}）",
        f"- 平均字符准确率（1-编辑距离）：{char_avg:.1%}",
        f"- 平均单张耗时：{dt / total * 1000:.0f} ms（含检测+识别）",
        "",
        "| 图片 | GT | 识别 | 精确匹配 | 字符准确率 |",
        "|---|---|---|---|---|",
    ]
    for image, gt, pred, ok, ca in examples:
        lines.append(f"| {image} | {gt} | {pred} | {'✓' if ok else '✗'} | {ca:.0%} |")
    lines += [
        "",
        "> 说明：本结果为未微调基线（通用 OCR 模型直接用于车牌），精确匹配率受省份汉字与字体影响；"
        "提升路线 = PaddleOCR rec 在 CCPD 上微调（见 README roadmap）。",
    ]
    out = Path("docs/plate_rec_baseline.md")
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
