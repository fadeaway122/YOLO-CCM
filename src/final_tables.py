"""Assemble every paper-ready table from finished runs (markdown + csv)."""
from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

CODE = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(CODE / ".yolo"))
sys.path.insert(0, str(CODE / "src"))

RUNS = CODE / "runs"
OUT = CODE / "results" / "tables"

VARIANT_CFG = {
    "base": "cfg/yolov8n-base.yaml",
    "c": "cfg/yolov8n-c.yaml",
    "cg": "cfg/yolov8n-cg.yaml",
    "m": "cfg/yolov8n-m.yaml",
    "cc": "cfg/yolov8n-cc.yaml",
    "cm": "cfg/yolov8n-cm.yaml",
    "cgm": "cfg/yolov8n-cgm.yaml",
    "ccm": "cfg/yolov8n-ccm.yaml",
}
LABEL = {
    "base": "YOLOv8n (baseline)", "c": "+ C2f_EMSC", "cg": "+ CGBlock", "m": "+ MSFD",
    "cc": "+ C2f_EMSC + CGBlock", "cm": "+ C2f_EMSC + MSFD", "cgm": "+ CGBlock + MSFD",
    "ccm": "YOLO-CCM (all three)",
}


def model_stats(cfg: str, nc: int = 4) -> tuple[int, float]:
    from patch_ultralytics import install
    from ultralytics.nn.tasks import DetectionModel
    from ultralytics.utils.torch_utils import get_flops

    install()
    m = DetectionModel(str(CODE / cfg), nc=nc, verbose=False)
    return sum(p.numel() for p in m.parameters()), get_flops(m, 640)


def load(name: str):
    p = RUNS / name / "result.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def split_name(run: str):
    """<model>_<dataset>_s<seed>"""
    parts = run.rsplit("_s", 1)
    if len(parts) != 2:
        return run, "?", 0
    return parts[0], "?", int(parts[1])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["# 实验表格自动汇总", ""]

    # ---------- 1. ablation (GRDDC) ----------
    lines += ["## Table A. 消融实验（GRDDC2020 Japan，100 epochs，seed 0）", "",
              "| 模型 | P (%) | R (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) | Params (M) | GFLOPs |",
              "|---|---|---|---|---|---|---|"]
    for k in ("base", "c", "cg", "m", "cc", "cm", "cgm", "ccm"):
        r = load(f"{k}_grddc_s0")
        if not r:
            lines.append(f"| {LABEL[k]} | - | - | - | - | - | - |")
            continue
        p, gf = model_stats(VARIANT_CFG[k])
        m = r["metrics"]
        lines.append(
            f"| {LABEL[k]} | {m['precision']*100:.2f} | {m['recall']*100:.2f} | "
            f"{m['mAP50']*100:.2f} | {m['mAP50_95']*100:.2f} | {p/1e6:.3f} | {gf:.2f} |"
        )
    lines.append("")

    # ---------- 2. per-class AP ----------
    lines += ["## Table B. 逐类 AP@0.5（GRDDC2020，seed 0）", "",
              "| 模型 | D00 纵向 | D10 横向 | D20 龟裂 | D40 坑槽 |", "|---|---|---|---|---|"]
    for k in ("base", "c", "cg", "m", "cc", "cm", "cgm", "ccm"):
        r = load(f"{k}_grddc_s0")
        if not r:
            continue
        ap = r["metrics"].get("per_class_map50") or []
        names = r["metrics"].get("names") or ["D00", "D10", "D20", "D40"]
        d = {n: a * 100 for n, a in zip(names, ap)}
        row = " | ".join(f"{d.get(n, float('nan')):.2f}" for n in ("D00", "D10", "D20", "D40"))
        lines.append(f"| {LABEL[k]} | {row} |")
    lines.append("")

    # ---------- 3. seeds ----------
    lines += ["## Table C. 多种子（mean ± std，mAP@0.5 / mAP@0.5:0.95）", "",
              "| 模型 | n | mAP@0.5 | mAP@0.5:0.95 |", "|---|---|---|---|"]
    for k in ("base", "ccm"):
        vals50, vals95 = [], []
        for s in range(4):
            r = load(f"{k}_grddc_s{s}")
            if r:
                vals50.append(r["metrics"]["mAP50"] * 100)
                vals95.append(r["metrics"]["mAP50_95"] * 100)
        if not vals50:
            continue
        f = lambda v: f"{mean(v):.2f} ± {pstdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}"
        lines.append(f"| {LABEL[k]} | {len(vals50)} | {f(vals50)} | {f(vals95)} |")
    lines.append("")

    # ---------- 4. baselines ----------
    lines += ["## Table D. 现代基线（GRDDC2020 Japan，同一划分/预算）", "",
              "| 模型 | P (%) | R (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) |", "|---|---|---|---|---|"]
    for w in ("yolov5nu", "yolov9t", "yolov10n", "yolo11n", "yolov3tinyu"):
        r = load(f"{w}_grddc_s0")
        if not r:
            lines.append(f"| {w} | - | - | - | - |")
            continue
        m = r["metrics"]
        lines.append(f"| {w} | {m['precision']*100:.2f} | {m['recall']*100:.2f} | "
                     f"{m['mAP50']*100:.2f} | {m['mAP50_95']*100:.2f} |")
    lines.append("")

    # ---------- 5. RDD2022 ----------
    lines += ["## Table E. RDD2022 China（clip 划分 8:1:1）", "",
              "| 模型 | P (%) | R (%) | mAP@0.5 (%) | mAP@0.5:0.95 (%) |", "|---|---|---|---|---|"]
    for k in ("base", "ccm"):
        r = load(f"{k}_rdd2022_s0")
        if not r:
            lines.append(f"| {LABEL[k]} | - | - | - | - |")
            continue
        m = r["metrics"]
        lines.append(f"| {LABEL[k]} | {m['precision']*100:.2f} | {m['recall']*100:.2f} | "
                     f"{m['mAP50']*100:.2f} | {m['mAP50_95']*100:.2f} |")
    lines.append("")

    # ---------- 6. efficiency ----------
    eff_dir = CODE / "results" / "efficiency"
    if eff_dir.exists():
        lines += ["## Table F. 效率（640×640, batch 1）", "",
                  "| 模型 | Params (M) | GFLOPs | GPU 中位延迟 (ms) | GPU FPS | CPU 中位延迟 (ms) | 权重大小 (MB) |",
                  "|---|---|---|---|---|---|---|"]
        for f in sorted(eff_dir.glob("*.json")):
            e = json.loads(f.read_text(encoding="utf-8"))
            lines.append(
                f"| {f.stem} | {e['params_M']} | {e['gflops']} | {e.get('cuda_median_ms','-')} | "
                f"{e.get('cuda_fps','-')} | {e.get('cpu_median_ms','-')} | {e['size_MB']} |"
            )
        lines.append("")

    text = "\n".join(lines)
    (OUT / "paper_tables.md").write_text(text, encoding="utf-8")
    print(text)
    print("\nwrote", OUT / "paper_tables.md")


if __name__ == "__main__":
    main()
