# license-plate-ocr

基于 PaddleOCR 的文字检测与识别项目（街景基准完成，车牌检测+识别微调完成）。

> 仓库：https://github.com/Hearzn21/license-plate-ocr

## 结果速览

| 任务 | 指标 |
| --- | --- |
| 街景文字识别（10 帧基准） | 检出 21 处文字区域、平均置信度 0.976 |
| 车牌检测（CCPD-Green，yolov8n） | **mAP50 0.9998** |
| 车牌识别（PP-OCRv3 rec 微调） | 官方验证集精确匹配 **83.7%**、端到端 **81.2%**（基线 9.6%） |

> 完整数字见 docs/metrics.md、docs/plate_det.md、docs/plate_rec_finetuned.md。

## 端到端演示（检测框 + 微调识别文本）

![plate demo](assets/plate_demo.jpg)

检测：yolov8n（mAP50 0.9998）｜ 识别：PP-OCRv3 微调模型（本例输出 皖AF03277，置信度 0.848）

## Roadmap

- [x] 街景帧文字检测与识别 demo
- [x] 10 帧街景批量基准（检出 21 处文字区域、平均置信度 0.976、422 ms/帧，见 docs/metrics.md）
- [x] 车牌检测训练（CCPD-Green 新能源车牌，yolov8n，**mAP50 0.9998**，见 docs/plate_det.md）
- [x] 车牌识别基线评估（RapidOCR 未微调：精确匹配 9.6%、字符准确率 39.7%，见 docs/plate_rec_baseline.md）
- [x] 车牌识别微调（PP-OCRv3 rec：官方验证集 83.7%，端到端 81.2%，见 docs/plate_rec_finetuned.md）

## 目录结构

```
license-plate-ocr/
├─ tools/
│  ├─ ocr_demo.py            # 街景文字检测识别 demo（PaddleOCR/RapidOCR 双引擎回退）
│  ├─ bench_ocr.py           # 10 帧街景批量基准
│  ├─ ccpd2yolo.py           # CCPD 文件名解码 → YOLO 格式（含车牌文本解码）
│  ├─ build_rec_dataset.py   # 识别训练集构建（GT 框裁剪 + 文件名解码标签）
│  ├─ detect_crops.py        # 检测器预测框裁剪（端到端评估用）
│  ├─ rec_eval_paddle.py     # 微调识别模型端到端评估
│  └─ patch_rec_yaml.py      # 微调配置直写工具
├─ docs/
│  ├─ metrics.md             # 街景基准
│  ├─ plate_det.md           # 车牌检测训练指标
│  ├─ plate_rec_baseline.md  # 未微调识别基线（9.6%）
│  └─ plate_rec_finetuned.md # 识别微调结果与踩坑记录
├─ assets/                   # 示例图
├─ requirements.txt
└─ run_rec_finetune.ps1      # 识别微调一键链（paddle 2.6 GPU）
```

## 快速开始

```bash
# 1. 街景文字识别 demo（复用 P1 venv）
D:\cv\steel-defect-detection\.venv\Scripts\python.exe tools/ocr_demo.py --image assets/street_frame.jpg

# 2. 车牌检测：CCPD 文件名解码 → YOLO 格式（D:/datasets/CCPD2020 为 CCPD-Green 子集）
D:\cv\steel-defect-detection\.venv\Scripts\python.exe tools/ccpd2yolo.py \
    --src D:/datasets/CCPD2020/CCPD2020/ccpd_green --out D:/datasets/CCPD-yolo

# 3. 车牌检测训练（yolov8n，60 epochs）
yolo train model=yolov8n.pt data=D:/datasets/CCPD-yolo/data.yaml epochs=60

# 4. 识别微调（paddle 2.6.2 GPU + PaddleOCR 原生训练器，详见 docs/plate_rec_finetuned.md）
powershell -File run_rec_finetune.ps1
```

> 说明：微调后的识别权重约 274MB，未随仓库上传；完整复现路径（数据构建、预训练下载、配置生成）均在本仓库脚本与 docs/plate_rec_finetuned.md 中，可一键重现 83.7%/81.2% 的全部数字。本仓库由 paddleocr-demo 更名而来，旧链接自动重定向。

