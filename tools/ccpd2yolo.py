# -*- coding: utf-8 -*-
"""CCPD2020-Green（新能源车牌）文件名标注 -> YOLO 格式 + 识别 GT 表。

用法:
    python tools/ccpd2yolo.py --src D:/datasets/CCPD2020/CCPD2020/ccpd_green --out D:/datasets/CCPD-yolo
说明:
    - CCPD 文件名即标注: [时间戳]-[面积_倾斜]-[x1&y1_x2&y2]-[四角点]-[字符编码]-[亮度]-[模糊度].jpg
    - 新能源车牌为 8 位: 省份汉字 + 7 个字母/数字（字母表不含 I/O）
"""
import argparse
import csv
import random
import shutil
from pathlib import Path

PROVINCES = ["皖", "沪", "津", "渝", "冀", "晋", "蒙", "辽", "吉", "黑", "苏", "浙", "京", "闽",
             "赣", "鲁", "豫", "鄂", "湘", "粤", "桂", "琼", "川", "贵", "云", "藏", "陕", "甘",
             "青", "宁", "新"]
ADS = (list("ABCDEFGHJKLMNPQRSTUVWXYZ") + [str(i) for i in range(10)])  # 34 项, 无 I/O

MAX_TRAIN = 3500  # 训练规模控制（5769 张里抽样）


def parse_name(name: str):
    """返回 (bbox_xyxy, plate_text) 或 None。"""
    stem = Path(name).stem
    parts = stem.split("-")
    if len(parts) < 6:
        return None
    bbox = parts[2]          # x1&y1_x2&y2
    chars = parts[4]         # p0_p1_..._p7
    try:
        x1s, y1x2s = bbox.split("_")
        x1, y1 = map(int, x1s.split("&"))
        x2, y2 = map(int, y1x2s.split("&"))
        idx = [int(c) for c in chars.split("_")]
        if len(idx) != 8 or idx[0] >= len(PROVINCES) or any(i >= len(ADS) for i in idx[1:]):
            return None
        plate = PROVINCES[idx[0]] + "".join(ADS[i] for i in idx[1:])
        return (x1, y1, x2, y2), plate
    except (ValueError, IndexError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=r"D:\datasets\CCPD2020\CCPD2020\ccpd_green")
    ap.add_argument("--out", default=r"D:\datasets\CCPD-yolo")
    ap.add_argument("--val-ratio", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    src, out = Path(args.src), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "images" / "train").mkdir(parents=True, exist_ok=True)
    (out / "images" / "val").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "train").mkdir(parents=True, exist_ok=True)
    (out / "labels" / "val").mkdir(parents=True, exist_ok=True)

    train_imgs = sorted((src / "train").glob("*.jpg"))
    val_imgs = sorted((src / "val").glob("*.jpg")) if (src / "val").exists() else []
    rng = random.Random(args.seed)
    rng.shuffle(train_imgs)
    train_imgs = train_imgs[:MAX_TRAIN]

    from PIL import Image
    n_train = n_val = 0
    val_rows = []
    for img in train_imgs:
        parsed = parse_name(img.name)
        if not parsed:
            continue
        (x1, y1, x2, y2), plate = parsed
        is_val = rng.random() < args.val_ratio
        split = "val" if is_val else "train"
        shutil.copy(img, out / "images" / split / img.name)
        W, H = Image.open(img).size
        cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
        w, h = (x2 - x1) / W, (y2 - y1) / H
        (out / "labels" / split / (img.stem + ".txt")).write_text(
            f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n", encoding="utf-8")
        if is_val:
            n_val += 1
            val_rows.append((img.name, plate))
        else:
            n_train += 1

    for img in val_imgs[:500]:  # 官方 val 也并入验证集（不参与训练）
        parsed = parse_name(img.name)
        if not parsed:
            continue
        (x1, y1, x2, y2), plate = parsed
        shutil.copy(img, out / "images" / "val" / img.name)
        W, H = Image.open(img).size
        cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
        w, h = (x2 - x1) / W, (y2 - y1) / H
        (out / "labels" / "val" / (img.stem + ".txt")).write_text(
            f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}\n", encoding="utf-8")
        n_val += 1
        val_rows.append((img.name, plate))

    (out / "data.yaml").write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n  0: license_plate\n",
        encoding="utf-8",
    )
    with open(out / "val_plates.csv", "w", newline="", encoding="utf-8") as f:
        wcsv = csv.writer(f)
        wcsv.writerow(["image", "plate"])
        wcsv.writerows(val_rows)
    print(f"完成: train {n_train} 张, val {n_val} 张 -> {out}")


if __name__ == "__main__":
    main()
