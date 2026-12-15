"""Collect every experiment artefact into one self-contained folder."""
from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
RUNS = CODE / "runs"
OUT = CODE / "汇总_实验数据"

# model key -> (display name, cfg for params)
MODELS = {
    "base": ("YOLOv8n baseline", "cfg/yolov8n-base.yaml"),
    "c": ("+ C2f_EMSC", "cfg/yolov8n-c.yaml"),
    "cg": ("+ CGBlock", "cfg/yolov8n-cg.yaml"),
    "m": ("+ MSFD", "cfg/yolov8n-m.yaml"),
    "cc": ("+ C2f_EMSC + CGBlock", "cfg/yolov8n-cc.yaml"),
    "cm": ("+ C2f_EMSC + MSFD", "cfg/yolov8n-cm.yaml"),
    "cgm": ("+ CGBlock + MSFD", "cfg/yolov8n-cgm.yaml"),
    "ccm": ("YOLO-CCM (all three)", "cfg/yolov8n-ccm.yaml"),
    "base_w19": ("YOLOv8n w=0.19 control", "cfg/yolov8n-w19.yaml"),
    "yolo11n": ("YOLO11n", None),
}

DATA_NAMES = {"grddc": "GRDDC2020-Japan", "rdd2022": "RDD2022-China", "rdd2022_china": "RDD2022-China"}


def parse_run(name: str):
    """<model>_<dataset>_s<seed> -> (model_key, dataset, seed)"""
    body, _, seed = name.rpartition("_s")
    if not body:
        return name, "?", 0
    for ds in ("rdd2022", "grddc"):
        if body.endswith(ds):
            return body[: -len(ds) - 1], ds, int(seed)
    return body, "?", int(seed)


def params_of(cfg: str | None) -> str:
    if not cfg:
        return ""
    try:
        import os
        import sys

        os.environ.setdefault("YOLO_CONFIG_DIR", str(CODE / ".yolo"))
        sys.path.insert(0, str(CODE / "src"))
        from patch_ultralytics import install
        from ultralytics.nn.tasks import DetectionModel

        install()
        m = DetectionModel(str(CODE / cfg), nc=4, verbose=False)
        return f"{sum(p.numel() for p in m.parameters())/1e6:.3f}"
    except Exception:
        return ""


def main() -> None:
    if OUT.exists():
        shutil.rmtree(OUT)
    dirs = {k: OUT / k for k in (
        "01_训练曲线数据", "02_指标结果", "03_论文图表", "04_汇总表格", "05_文档", "06_权重")}
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)

    rows = []
    for run in sorted(RUNS.iterdir()):
        if not run.is_dir():
            continue
        res = run / "result.json"
        if not res.exists():
            continue
        r = json.loads(res.read_text(encoding="utf-8"))
        model_key, dataset, seed = parse_run(run.name)
        m = r["metrics"]
        display, cfg = MODELS.get(model_key, (model_key, None))

        # curves
        curve = run / "results.csv"
        if curve.exists():
            shutil.copy2(curve, dirs["01_训练曲线数据"] / f"{run.name}_results.csv")

        rows.append({
            "run": run.name,
            "model": display,
            "dataset": DATA_NAMES.get(dataset, dataset),
            "seed": seed,
            "params_M": params_of(cfg) if cfg else "",
            "precision": round(m["precision"] * 100, 2),
            "recall": round(m["recall"] * 100, 2),
            "mAP50": round(m["mAP50"] * 100, 2),
            "mAP50_95": round(m["mAP50_95"] * 100, 2),
            "train_minutes": round(r.get("train_seconds", 0) / 60, 1),
            "split": r.get("split", ""),
        })
        # per-class
        pc = run / "per_class.csv"
        names = m.get("names") or []
        with pc.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["class", "AP50", "AP50-95", "precision", "recall"])
            for i, nm in enumerate(names):
                w.writerow([nm,
                            round(m["per_class_map50"][i] * 100, 2) if i < len(m.get("per_class_map50", [])) else "",
                            round(m["per_class_map"][i] * 100, 2) if i < len(m.get("per_class_map", [])) else "",
                            round(m["per_class_p"][i] * 100, 2) if i < len(m.get("per_class_p", [])) else "",
                            round(m["per_class_r"][i] * 100, 2) if i < len(m.get("per_class_r", [])) else ""])
        shutil.copy2(pc, dirs["02_指标结果"] / f"{run.name}_per_class.csv")
        shutil.copy2(res, dirs["02_指标结果"] / f"{run.name}_metrics.json")

        # best weights
        w = run / "weights" / "best.pt"
        if w.exists():
            shutil.copy2(w, dirs["06_权重"] / f"{run.name}_best.pt")

    rows.sort(key=lambda x: (x["dataset"], x["model"], x["seed"]))
    with (dirs["04_汇总表格"] / "全部结果汇总.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    # figures / tables / docs
    for f in (CODE / "results" / "figures").glob("fig*.png"):
        shutil.copy2(f, dirs["03_论文图表"] / f.name)
    for f in (CODE / "results" / "figures").glob("dataset_stats_*.png"):
        shutil.copy2(f, dirs["03_论文图表"] / f.name)
    for f in (CODE / "results" / "tables").glob("*"):
        if f.is_file():
            shutil.copy2(f, dirs["04_汇总表格"] / f.name)
    for name in ("PROTOCOL.md", "EVIDENCE_MAP.md", "RESPONSE_DRAFT.md"):
        p = CODE / "results" / name
        if p.exists():
            shutil.copy2(p, dirs["05_文档"] / name)
    # final paper tables regenerated
    import subprocess
    import sys as _s

    subprocess.run([_s.executable, str(CODE / "src" / "final_tables.py")], cwd=CODE,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    p = CODE / "results" / "tables" / "paper_tables.md"
    if p.exists():
        shutil.copy2(p, dirs["04_汇总表格"] / "paper_tables.md")

    # README
    readme = [
        "# 实验数据汇总包",
        "",
        f"生成时间：{__import__('time').strftime('%Y-%m-%d %H:%M')}",
        "",
        "## 目录说明",
        "",
        "| 目录 | 内容 | 对应论文位置 |",
        "|---|---|---|",
        "| `01_训练曲线数据/` | 每个 run 的 `results.csv`（epoch, loss, P, R, mAP@0.5, mAP@0.5:0.95） | 图 10 训练曲线 |",
        "| `02_指标结果/` | 每个 run 的 `*_metrics.json`（含逐类 AP）与 `*_per_class.csv` | 表 3/4/5、逐类 AP 表 |",
        "| `03_论文图表/` | 图 7、8、9、10 与数据集统计图（PNG, 300 dpi） | 图 6–10 |",
        "| `04_汇总表格/` | `全部结果汇总.csv`、`paper_tables.md`、`layer_config.csv` | 表 3–6、逐层参数表 |",
        "| `05_文档/` | 数据集与实验协议、审稿意见证据对照、response 草稿 | Methods + 回复信 |",
        "| `06_权重/` | 每个 run 的 `best.pt` | 复现/发布 |",
        "",
        "## 关键结果（GRDDC2020 Japan, test split, 100 epochs）",
        "",
        "| 模型 | mAP@0.5 | mAP@0.5:0.95 |",
        "|---|---|---|",
    ]
    for r in rows:
        if r["dataset"] == "GRDDC2020-Japan":
            readme.append(f"| {r['model']} (seed {r['seed']}) | {r['mAP50']} | {r['mAP50_95']} |")
    readme += [
        "",
        "## 复现",
        "",
        "```powershell",
        "python src/make_figures.py --which all     # 重画图 7-10",
        "python src/final_tables.py                 # 重算表格",
        "python src/train.py --name <run> --resume   # 断点续训",
        "```",
    ]
    (OUT / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print(f"collected {len(rows)} runs -> {OUT}")
    for d in dirs.values():
        n = len(list(d.iterdir()))
        print(f"  {d.name}: {n} files")


if __name__ == "__main__":
    main()
