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

## Roadmap

- [x] 街景帧文字检测与识别 demo
- [x] 10 帧街景批量基准（检出 21 处文字区域、平均置信度 0.976、422 ms/帧，见 docs/metrics.md）
- [x] 车牌检测训练（CCPD-Green 新能源车牌，yolov8n，**mAP50 0.9998**，见 docs/plate_det.md）
- [x] 车牌识别基线评估（RapidOCR 未微调：精确匹配 9.6%、字符准确率 39.7%，见 docs/plate_rec_baseline.md）
- [x] 车牌识别微调（PP-OCRv3 rec：官方验证集 83.7%，端到端 81.2%，见 docs/plate_rec_finetuned.md）

## 快速开始

```bash
# 复用 P1 venv
D:\cv\steel-defect-detection\.venv\Scripts\python.exe tools/ocr_demo.py --image assets/street_frame.jpg
```

