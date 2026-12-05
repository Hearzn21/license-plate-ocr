# paddleocr-demo

基于 PaddleOCR 的文字检测与识别 demo（已完成）。

> 仓库：https://github.com/Hearzn21/paddleocr-demo（待推送）

## Roadmap

- [x] 街景帧文字检测与识别 demo
- [x] 10 帧街景批量基准（检出 21 处文字区域、平均置信度 0.976、422 ms/帧，见 docs/metrics.md）
- [ ] 车牌识别方向（CCPD 数据微调）

## 快速开始

```bash
# 复用 P1 venv
D:\cv\steel-defect-detection\.venv\Scripts\python.exe tools/ocr_demo.py --image assets/street_frame.jpg
```
