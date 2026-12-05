# -*- coding: utf-8 -*-
"""OCR 批量基准: 对 N 帧街景图像运行识别, 统计检出区域数/平均置信度/平均耗时。

用法:
    python tools/bench_ocr.py --imgs assets/frames --out docs/metrics.md
"""
import argparse
import time
from pathlib import Path

from rapidocr_onnxruntime import RapidOCR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--imgs", default="assets/frames")
    ap.add_argument("--out", default="docs/metrics.md")
    args = ap.parse_args()

    imgs = sorted(Path(args.imgs).glob("*.jpg"))
    if not imgs:
        raise SystemExit(f"{args.imgs} 下没有图片")

    engine = RapidOCR()
    rows = []
    total_regions, total_time = 0, 0.0
    confs = []
    for img in imgs:
        t0 = time.perf_counter()
        result, _ = engine(str(img))
        dt = time.perf_counter() - t0
        texts = []
        if result:
            for box, text, score in result:
                texts.append((text, float(score)))
                confs.append(float(score))
        total_regions += len(texts)
        total_time += dt
        best = max(texts, key=lambda x: x[1]) if texts else ("(无)", 0.0)
        rows.append((img.stem, len(texts), best[0][:24], best[1], dt * 1000))

    n = len(imgs)
    avg_conf = sum(confs) / len(confs) if confs else 0.0
    md = [
        "# OCR 街景文字识别基准（RapidOCR / ONNX Runtime 部署）",
        "",
        f"- 测试集：{n} 帧街景视频帧（P2 演示视频抽取）",
        f"- 检出文字区域：{total_regions} 处（平均 {total_regions / n:.1f} 处/帧）",
        f"- 平均识别置信度：{avg_conf:.3f}",
        f"- 平均耗时：{total_time / n * 1000:.0f} ms/帧",
        "",
        "| 帧 | 检出区域 | 最高置信度文本 | 置信度 | 耗时(ms) |",
        "|---|---|---|---|---|",
    ]
    for stem, cnt, text, score, ms in rows:
        md.append(f"| {stem} | {cnt} | {text} | {score:.3f} | {ms:.0f} |")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))
    print(f"\n结果已写入: {args.out}")


if __name__ == "__main__":
    main()
