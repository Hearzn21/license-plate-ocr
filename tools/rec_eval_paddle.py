# -*- coding: utf-8 -*-
"""端到端第二步：微调识别模型评估（纯 paddle 进程，避开 torch DLL）。

用法:
    python tools/rec_eval_paddle.py
"""
import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import paddle

PADDLEOCR = r"D:\cv\steel-defect-detection\.venv\Lib\site-packages\paddlex\repo_manager\repos\PaddleOCR"
sys.path.insert(0, PADDLEOCR)

import yaml
from ppocr.data import create_operators, transform
from ppocr.data import imaug as imaug_module
from ppocr.modeling.architectures import build_model
from ppocr.postprocess import build_post_process


def load_yml(path):
    return yaml.load(open(path, "rb"), Loader=yaml.SafeLoader)

CFG = r"D:\cv\steel-defect-detection\.venv\Lib\site-packages\paddlex\repo_apis\PaddleOCR_api\configs\PP-OCRv3_mobile_rec.yaml"
CKPT = r"D:\datasets\CCPD-rec\output\latest"
CROPS = r"D:\datasets\CCPD-e2e\crops"
GT = r"D:\datasets\CCPD-yolo\val_plates.csv"


def norm(text):
    return "".join(ch for ch in text if ch.isalnum() or "\u4e00" <= ch <= "\u9fff")


def main():
    config = load_yml(CFG)
    gcfg = config["Global"]
    gcfg["use_gpu"] = True
    gcfg["checkpoints"] = CKPT

    # 与 train.py 相同: 由字符字典注入 out_channels
    char_num = len(open(gcfg["character_dict_path"], encoding="utf-8").readlines())
    out_channels_list = {"CTCLabelDecode": char_num, "SARLabelDecode": char_num + 2}
    config["Architecture"]["Head"]["out_channels_list"] = out_channels_list

    model = build_model(config["Architecture"])
    sd = paddle.load(CKPT + ".pdparams")
    model.set_state_dict(sd)
    model.eval()

    # 推理操作链：仅 DecodeImage + RecResizeImg（不含标签编码）
    t_all = config["Eval"]["dataset"]["transforms"]
    infer_ops = []
    for item in t_all:
        name, param = list(item.items())[0]
        if name in ("DecodeImage", "RecResizeImg"):
            p = {} if param is None else dict(param)
            p.update(gcfg)
            infer_ops.append(getattr(imaug_module, name)(**p))
    post = build_post_process(config["PostProcess"], gcfg)

    gt_map = {}
    for row in csv.reader(open(GT, encoding="utf-8")):
        if len(row) == 2 and row[0] != "image":
            gt_map[row[0]] = row[1]

    crops = sorted(Path(CROPS).glob("*.jpg"))
    total = exact = 0
    char_sum = 0.0
    examples = []
    t0 = time.perf_counter()
    for crop in crops:
        gt_plate = gt_map.get(crop.name)
        if gt_plate is None:
            continue
        total += 1
        data = {"image": open(str(crop), "rb").read()}
        batch = transform(data, infer_ops)
        image = paddle.to_tensor(batch["image"]).unsqueeze(0)
        with paddle.no_grad():
            pred = model(image)
        if isinstance(pred, dict):
            out = pred["ctc"] if "ctc" in pred.keys() else list(pred.values())[0]
        else:
            out = pred
        r = post(out, None)
        item = r[0]
        pred_text = str(item[0] if isinstance(item, tuple) else item)
        gt_n, pred_n = norm(gt_plate), norm(pred_text)
        ok = pred_n == gt_n
        exact += int(ok)
        # 编辑距离字符准确率
        la, lb = len(gt_n), len(pred_n)
        dp = [[0] * (lb + 1) for _ in range(la + 1)]
        for i in range(la + 1):
            dp[i][0] = i
        for j in range(lb + 1):
            dp[0][j] = j
        for i in range(1, la + 1):
            for j in range(1, lb + 1):
                dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1,
                               dp[i - 1][j - 1] + (gt_n[i - 1] != pred_n[j - 1]))
        char_sum += 1 - dp[la][lb] / max(la, lb, 1)
        if len(examples) < 8:
            examples.append((crop.name, gt_plate, pred_text, ok))

    dt = time.perf_counter() - t0
    exact_acc = exact / total if total else 0
    char_avg = char_sum / total if total else 0
    lines = [
        "# 车牌识别端到端评估（YOLOv8n 检测框 + PP-OCRv3 微调识别）",
        "",
        f"- 测试集：{total} 张（检测器预测框裁剪，含检测漏检为空的样例）",
        f"- 精确匹配准确率：{exact_acc:.1%}（{exact}/{total}）",
        f"- 平均字符准确率（1-编辑距离）：{char_avg:.1%}",
        f"- 平均单张识别耗时：{dt / total * 1000:.0f} ms（不含检测）",
        "",
        "| 图片 | GT | 识别 | 匹配 |",
        "|---|---|---|---|",
    ]
    for name, gt, pred, ok in examples:
        lines.append(f"| {name} | {gt} | {pred} | {'✓' if ok else '✗'} |")
    lines += [
        "",
        "> 对比：未微调 RapidOCR 基线精确匹配 9.6%（docs/plate_rec_baseline.md）。",
    ]
    out = Path("docs/plate_rec_finetuned.md")
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
