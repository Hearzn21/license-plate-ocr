# -*- coding: utf-8 -*-
"""构建 PaddleOCR rec 微调数据集：车牌裁剪图 + train.txt/val.txt。

用法:
    python tools/build_rec_dataset.py --yolo D:/datasets/CCPD-yolo --src D:/datasets/CCPD2020/CCPD2020/ccpd_green --out D:/datasets/CCPD-rec
说明:
    - 车牌文本从 CCPD 文件名重新解码（train 也解码，与 val_plates.csv 逻辑一致）；
    - 裁剪按 YOLO 标签的 GT 框 + 15% 边距，高度归一化到 48（保持宽高比）。
"""
import argparse
import random
import shutil
from pathlib import Path

import cv2

PROVINCES = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽",
             "赣", "鲁", "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘",
             "青", "宁", "新"]
ADS = (list("ABCDEFGHJKLMNPQRSTUVWXYZ") + [str(i) for i in range(10)])


def plate_from_name(name):
    parts = Path(name).stem.split("-")
    if len(parts) < 6:
        return None
    try:
        idx = [int(c) for c in parts[4].split("_")]
        if len(idx) != 8 or idx[0] >= len(PROVINCES) or any(i >= len(ADS) for i in idx[1:]):
            return None
        return PROVINCES[idx[0]] + "".join(ADS[i] for i in idx[1:])
    except (ValueError, IndexError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--yolo", default=r"D:\datasets\CCPD-yolo")
    ap.add_argument("--src", default=r"D:\datasets\CCPD2020\CCPD2020\ccpd_green")
    ap.add_argument("--out", default=r"D:\datasets\CCPD-rec")
    ap.add_argument("--max-train", type=int, default=3200)
    args = ap.parse_args()

    yolo, out = Path(args.yolo), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    img_dir = out / "images"
    img_dir.mkdir(parents=True)

    rows = {"train": [], "val": []}
    rng = random.Random(42)
    for split in ("train", "val"):
        for img in sorted((yolo / "images" / split).glob("*.jpg")):
            plate = plate_from_name(img.name)
            lbl = yolo / "labels" / split / (img.stem + ".txt")
            if not plate or not lbl.exists():
                continue
            boxes = []
            for line in lbl.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if p and int(p[0]) == 0:
                    boxes.append([float(x) for x in p[1:]])
            if not boxes:
                continue
            im = cv2.imread(str(img))
            if im is None:
                continue
            H, W = im.shape[:2]
            cx, cy, bw, bh = boxes[0]
            x1 = int((cx - bw / 2) * W) - int(0.15 * bw * W)
            y1 = int((cy - bh / 2) * H) - int(0.15 * bh * H)
            x2 = int((cx + bw / 2) * W) + int(0.15 * bw * W)
            y2 = int((cy + bh / 2) * H) + int(0.15 * bh * H)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(W, x2), min(H, y2)
            crop = im[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            h = 48
            w = max(8, int(crop.shape[1] * h / crop.shape[0]))
            crop = cv2.resize(crop, (w, h), interpolation=cv2.INTER_CUBIC)
            name = f"{split}_{img.stem}.jpg"
            cv2.imwrite(str(img_dir / name), crop)
            rows[split].append(f"images/{name}\t{plate}")

    if len(rows["train"]) > args.max_train:
        rows["train"] = rng.sample(rows["train"], args.max_train)
    (out / "train.txt").write_text("\n".join(rows["train"]) + "\n", encoding="utf-8")
    (out / "val.txt").write_text("\n".join(rows["val"]) + "\n", encoding="utf-8")
    print(f"完成: train {len(rows['train'])} 张, val {len(rows['val'])} 张 -> {out}")


if __name__ == "__main__":
    main()
