# -*- coding: utf-8 -*-
"""把微调参数直接写入 PP-OCRv3 rec yaml（-o 覆盖在此 legacy 配置上不可靠）。"""
import sys

import yaml

P = r"D:\cv\steel-defect-detection\.venv\Lib\site-packages\paddlex\repo_apis\PaddleOCR_api\configs\PP-OCRv3_mobile_rec.yaml"

mode = sys.argv[1]
resume = len(sys.argv) > 2 and sys.argv[2] == "resume"
d = yaml.safe_load(open(P, encoding="utf-8"))
d["Global"].update({
    "model": "PP-OCRv3_mobile_rec",
    "mode": mode,
    "dataset_dir": "D:/datasets/CCPD-rec",
    "device": "gpu:0",
    "output": "D:/datasets/CCPD-rec/output",
    "epoch_num": 60,
    "print_batch_step": 20,
    "pretrained_model": "D:/datasets/CCPD-rec/pretrain/student_best.pdparams",
    "save_model_dir": "D:/datasets/CCPD-rec/output",
    "character_dict_path": "D:/datasets/CCPD-rec/dict.txt",
})
# 存档触发偶发死锁：仅训练结束时存档
d["Global"]["save_epoch_step"] = 60
if resume:
    d["Global"]["checkpoints"] = "D:/datasets/CCPD-rec/output/latest"
    d["Global"]["pretrained_model"] = None
    print("续训模式: checkpoints -> output/latest")
d["Optimizer"]["lr"]["learning_rate"] = 0.0005
d["Train"]["loader"]["batch_size_per_card"] = 64
d["Train"].update({
    "log_interval": 20,
    "eval_interval": 1,
    "save_interval": 5,
    "batch_size": 64,
    "learning_rate": 0.0005,
    "epochs_iters": 60,
    "resume_path": None,
    "pretrain_weight_path": "D:/datasets/CCPD-rec/pretrain/student_best.pdparams",
})
d["Train"]["dataset"]["data_dir"] = "D:/datasets/CCPD-rec"
d["Train"]["dataset"]["label_file_list"] = ["D:/datasets/CCPD-rec/train.txt"]
d["Eval"]["dataset"]["data_dir"] = "D:/datasets/CCPD-rec"
d["Eval"]["dataset"]["label_file_list"] = ["D:/datasets/CCPD-rec/val.txt"]
# Windows 下 DataLoader 多进程易死锁：单进程加载
d["Train"]["loader"]["num_workers"] = 0
d["Train"]["loader"]["use_shared_memory"] = False
d["Eval"]["loader"]["num_workers"] = 0
d["Eval"]["loader"]["use_shared_memory"] = False
d["CheckDataset"] = {
    "convert": {"enable": False, "src_dataset_type": None},
    "split": {"enable": False, "train_percent": None, "val_percent": None},
}
d["Evaluate"] = {
    "weight_path": "D:/datasets/CCPD-rec/output/best_accuracy/best_accuracy.pdparams",
    "log_interval": 1,
}
d["Export"] = {"weight_path": None}
d["Predict"] = {
    "batch_size": 1,
    "model_dir": None,
    "input": None,
    "kernel_option": {"run_mode": "paddle"},
}
yaml.dump(d, open(P, "w", encoding="utf-8"), allow_unicode=True, sort_keys=False)
print(f"yaml 已更新, mode={mode}")
