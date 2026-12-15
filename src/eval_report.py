"""Aggregate run results into paper-ready tables (mean +/- std over seeds)."""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev

CODE = Path(__file__).resolve().parents[1]
RUNS = CODE / "runs"
OUT = CODE / "results" / "tables"


def load_results():
    for f in sorted(RUNS.glob("*/result.json")):
        try:
            yield json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue


def parse_name(name: str):
    """<model>_<dataset>_s<seed>  ->  (model, dataset, seed)"""
    m = re.match(r"(?P<model>.+?)_(?P<data>grddc2020|grddc|rdd2022|svrdd)(?:_crack)?_s(?P<seed>\d+)$", name)
    if m:
        return m.group("model"), m.group("data"), int(m.group("seed"))
    m = re.match(r"(?P<model>.+?)_s(?P<seed>\d+)$", name)
    if m:
        return m.group("model"), "unknown", int(m.group("seed"))
    return name, "unknown", 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    outdir = Path(a.out)
    outdir.mkdir(parents=True, exist_ok=True)

    groups = defaultdict(list)
    for r in load_results():
        model, data, seed = parse_name(r["name"])
        groups[(data, model)].append(r)

    rows = []
    for (data, model), rs in sorted(groups.items()):
        def stat(key):
            vals = [r["metrics"][key] for r in rs if r["metrics"].get(key) is not None]
            if not vals:
                return "", "", ""
            return f"{mean(vals)*100:.2f}", (f"{pstdev(vals)*100:.2f}" if len(vals) > 1 else "-"), f"{len(vals)}"

        p_m, p_s, n = stat("precision")
        r_m, r_s, _ = stat("recall")
        m50, m50_s, _ = stat("mAP50")
        m95, m95_s, _ = stat("mAP50_95")
        rows.append(
            {
                "dataset": data,
                "model": model,
                "n_seeds": n,
                "P_mean": p_m, "P_std": p_s,
                "R_mean": r_m, "R_std": r_s,
                "mAP50_mean": m50, "mAP50_std": m50_s,
                "mAP50-95_mean": m95, "mAP50-95_std": m95_s,
            }
        )

    csv_path = outdir / "main_table.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["dataset"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"wrote {csv_path} ({len(rows)} rows)")
    for r in rows:
        print(r)

    # per-class AP table (latest run per model)
    latest = {}
    for r in load_results():
        model, data, seed = parse_name(r["name"])
        latest[(data, model)] = r
    pc_rows = []
    for (data, model), r in sorted(latest.items()):
        names = r["metrics"].get("names") or []
        for i, ap in enumerate(r["metrics"].get("per_class_map50") or []):
            pc_rows.append(
                {
                    "dataset": data,
                    "model": model,
                    "class": names[i] if i < len(names) else str(i),
                    "AP50": round(ap * 100, 2),
                }
            )
    if pc_rows:
        pc = outdir / "per_class_ap.csv"
        with pc.open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=["dataset", "model", "class", "AP50"])
            wr.writeheader()
            wr.writerows(pc_rows)
        print(f"wrote {pc}")


if __name__ == "__main__":
    main()
