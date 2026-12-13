# -*- coding: utf-8 -*-
"""步骤2: 微调识别模型识别 _demo_crop.jpg (纯 paddle, 由 pwsh 直接调用)。"""
import sys
from pathlib import Path

import cv2
import paddle
import yaml

PADDLEOCR = r"D:\cv\steel-defect-detection\.venv\Lib\site-packages\paddlex\repo_manager\repos\PaddleOCR"
sys.path.insert(0, PADDLEOCR)

from ppocr.data import imaug as imaug_module
from ppocr.data import transform
from ppocr.modeling.architectures import build_model
from ppocr.postprocess import build_post_process

CFG = r"D:\cv\steel-defect-detection\.venv\Lib\site-packages\paddlex\repo_apis\PaddleOCR_api\configs\PP-OCRv3_mobile_rec.yaml"
CKPT = r"D:\datasets\CCPD-rec\output\latest"
OUT = Path("assets")

cfg = yaml.load(open(CFG, "rb"), Loader=yaml.SafeLoader)
g = cfg["Global"]
g["use_gpu"] = True
char_num = len(open(g["character_dict_path"], encoding="utf-8").readlines())
cfg["Architecture"]["Head"]["out_channels_list"] = {
    "CTCLabelDecode": char_num, "SARLabelDecode": char_num + 2}

model = build_model(cfg["Architecture"])
model.set_state_dict(paddle.load(CKPT + ".pdparams"))
model.eval()

ops = []
for item in cfg["Eval"]["dataset"]["transforms"]:
    name, param = list(item.items())[0]
    if name in ("DecodeImage", "RecResizeImg"):
        p = dict(param or {})
        p.update(g)
        ops.append(getattr(imaug_module, name)(**p))
post = build_post_process(cfg["PostProcess"], g)

data = {"image": open(str(OUT / "_demo_crop.jpg"), "rb").read()}
data = transform(data, ops)
img_t = paddle.to_tensor(data["image"]).unsqueeze(0)
with paddle.no_grad():
    pred = model(img_t)
out_t = pred if not isinstance(pred, dict) else pred["ctc"]
r2 = post(out_t, None)
item = r2[0]
text = str(item[0] if isinstance(item, tuple) else item)
(OUT / "_demo_text.txt").write_text(text, encoding="utf-8")
print("识别结果:", text)
