# 车牌识别微调结果（PP-OCRv3 rec + CCPD-Green）

> 评估工具：PaddleOCR 官方 eval.py（RecMetric 精确匹配 acc）
> 训练：CCPD-Green 2941 张车牌裁剪图，60 epochs，batch 64，lr 5e-4（cosine），预训练 PP-OCRv3 rec（Student 权重剥离前缀）

## 结果

| 评估口径 | 精确匹配准确率 | 说明 |
| --- | --- | --- |
| 未微调基线（RapidOCR） | 9.6% | 通用模型直接识别车牌 |
| 官方验证集（GT 框裁剪，1059 张） | **83.7%** | 识别器本身能力 |
| **端到端（检测器框裁剪，1052 张）** | **81.2%** | 检测+识别全链路，真实部署口径 |

**结论**：微调使车牌识别精确匹配率从 9.6% 提升至 81.2%（端到端口径，+71 个百分点），证明通用 OCR 模型必须经域微调才能胜任车牌字体。

## 训练细节

- 模型：PP-OCRv3 rec（MobileNetV1Enhance 骨干 + SVTR CTC 编码 + CTC/SAR 双头）
- 字符字典：ppocrv5 全量字典（18385 字符），车牌 31 省份 + 24 字母 + 10 数字全部覆盖
- 输出层因字典维度差异（18385 vs 6625）从头训练，其余层微调
- 工程踩坑（全部写入 commit 历史与工具脚本）：
  1. paddlex 插件注册缺失 → 安装 PaddleOCR 插件（Gitee 源）
  2. CPU 版 paddle 无法 GPU 训练 → 换 paddlepaddle-gpu（先后 3.3.1 cu126 / 2.6.2 cu118）
  3. paddle 3.3 与 torch（cu124）同名 DLL 冲突 → 直调原生训练器隔离进程
  4. 训练器每 epoch 存档触发 Windows 偶发死锁 → 定位后仅保留终局存档 + 断点续训
  5. 蒸馏预训练权重 Teacher/Student 前缀不匹配 → 剥离前缀重建

## 复现

```bash
# 训练（paddle 2.6.2 GPU + PaddleOCR 原生训练器）
powershell -File run_rec_finetune.ps1
# 评估（GT 裁剪）
python tools/eval.py -c <config> -o Global.checkpoints=D:/datasets/CCPD-rec/output/latest
```
