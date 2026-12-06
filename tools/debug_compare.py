# -*- coding: utf-8 -*-
"""对照调试：官方加载器 vs 自定义链，单张识别结果对比。"""
import sys

import numpy as np
import paddle
import yaml

PADDLEOCR = r"D:\cv\steel-defect-detection\.venv\Lib\site-packages\paddlex\repo_manager\repos\PaddleOCR"
sys.path.insert(0, PADDLEOCR)

from ppocr.data import create_operators, transform
from ppocr.data.simple_dataset import SimpleDataSet
from ppocr.modeling.architectures import build_model
from ppocr.postprocess import build_post_process

CFG = r"D:\cv\steel-defect-detection\.venv\Lib\site-packages\paddlex\repo_apis\PaddleOCR_api\configs\PP-OCRv3_mobile_rec.yaml"
CKPT = r"D:\datasets\CCPD-rec\output\latest"

config = yaml.load(open(CFG, "rb"), Loader=yaml.SafeLoader)
gcfg = config["Global"]
gcfg["use_gpu"] = True
gcfg["checkpoints"] = CKPT
char_num = len(open(gcfg["character_dict_path"], encoding="utf-8").readlines())
config["Architecture"]["Head"]["out_channels_list"] = {
    "CTCLabelDecode": char_num, "SARLabelDecode": char_num + 2}

model = build_model(config["Architecture"])
model.set_state_dict(paddle.load(CKPT + ".pdparams"))
model.eval()
post = build_post_process(config["PostProcess"], gcfg)

# 官方加载器取第一张
import logging
logging.basicConfig(level=logging.INFO)
ds = SimpleDataSet(config, "Eval", logging.getLogger("ppocr"))
data = ds[0]
data = data[0] if isinstance(data, list) else data
if isinstance(data, dict):
    print("官方 loader keys:", sorted(data.keys()))
    image = data["image"]
else:
    print("官方 loader 返回:", type(data).__name__, getattr(data, "shape", None))
    image = paddle.to_tensor(data).unsqueeze(0) if getattr(data, "ndim", 0) == 3 else paddle.to_tensor(data)
with paddle.no_grad():
    pred = model(image)
out = pred  # eval 模式直接返回 ctc 张量
r = post(out, None)
print("官方链路解码:", repr(r)[:120])

# 自定义链同图
first = open(r"D:\datasets\CCPD-rec\val.txt", encoding="utf-8").readline().strip().split("\t")
img_path = r"D:\datasets\CCPD-rec" + "/" + first[0]
d2 = {"image": open(img_path, "rb").read()}
b2 = transform(d2, ops)
i2 = paddle.to_tensor(b2["image"]).unsqueeze(0)
with paddle.no_grad():
    p2 = model(i2)
r2 = post(p2, None)
print("自定义链解码:", repr(r2)[:120])
print("GT:", first[1])
