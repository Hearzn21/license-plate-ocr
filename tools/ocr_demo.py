# -*- coding: utf-8 -*-
"""OCR 文字检测与识别 demo（PaddleOCR 优先，失败自动回退 RapidOCR）。

用法:
    python tools/ocr_demo.py --image assets/street_frame.jpg
产出:
    控制台打印识别文本+置信度, 标注图保存到 assets/ocr_result.jpg
"""
import argparse
from pathlib import Path

import cv2


def get_ocr():
    """优先 PaddleOCR, ImportError/初始化失败时回退 RapidOCR(onnxruntime)。"""
    try:
        import os
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import PaddleOCR
        # 关闭 3.x 新增的文档预处理子管线（Windows 上易崩溃且本 demo 用不到）
        engine = PaddleOCR(lang="ch", use_doc_orientation_classify=False,
                           use_doc_unwarping=False, use_textline_orientation=True)
        return engine, "paddleocr"
    except Exception as e:
        print(f"PaddleOCR 初始化失败({type(e).__name__}: {e}), 回退 RapidOCR")
        from rapidocr_onnxruntime import RapidOCR
        return RapidOCR(), "rapidocr"


def main():
    ap = argparse.ArgumentParser(description="OCR demo")
    ap.add_argument("--image", required=True)
    ap.add_argument("--save", default="assets/ocr_result.jpg")
    args = ap.parse_args()

    engine, kind = get_ocr()
    print(f"OCR 引擎: {kind}")

    img = cv2.imread(args.image)
    if img is None:
        raise SystemExit(f"无法读取图片: {args.image}")

    items = []  # (text, score, poly)
    if kind == "paddleocr":
        result = engine.predict(args.image)
        for res in result:
            polys = res.get("rec_polys", [])
            texts = res.get("rec_texts", [])
            scores = res.get("rec_scores", [])
            for poly, text, score in zip(polys, texts, scores):
                items.append((text, float(score), poly))
    else:
        result, _ = engine(args.image)
        if result:
            for box, text, score in result:
                items.append((text, float(score), box))

    for text, score, poly in items:
        pts = [(int(p[0]), int(p[1])) for p in poly]
        cv2.polylines(img, [cv2.convexHull(__import__("numpy").array(pts, dtype="int32"))],
                      True, (0, 255, 0), 2)

    Path(args.save).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.save, img)

    print("识别结果:")
    for text, score, _ in items:
        print(f"  [{score:.3f}] {text}")
    print(f"标注图已保存: {args.save}")


if __name__ == "__main__":
    main()
