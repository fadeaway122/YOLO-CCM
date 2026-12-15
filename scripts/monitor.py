"""Compact status of the experiment queue (used for periodic polling)."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
RUNS = CODE / "runs"
PLANS = CODE / "plans"


def last_row(p: Path):
    try:
        rows = [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(p.open(encoding="utf-8"))]
        return rows[-1] if rows else None
    except Exception:
        return None


def main() -> None:
    plan_names = sorted(PLANS.glob("*.json"))
    total_jobs, done_jobs = 0, 0
    for pf in plan_names:
        try:
            plan = json.loads(pf.read_text(encoding="utf-8"))
        except Exception:
            continue
        for j in plan["jobs"]:
            total_jobs += 1
            if (RUNS / j["name"] / "result.json").exists():
                done_jobs += 1

    print(f"==== {time.strftime('%Y-%m-%d %H:%M:%S')}  done {done_jobs}/{total_jobs} ====")
    for d in sorted(RUNS.iterdir()):
        if not d.is_dir():
            continue
        rc = d / "result.json"
        res = d / "results.csv"
        if rc.exists():
            r = json.loads(rc.read_text(encoding="utf-8"))
            m = r["metrics"]
            print(f"{d.name:22s} DONE   mAP50={m['mAP50']*100:5.2f} mAP50-95={m['mAP50_95']*100:5.2f} "
                  f"P={m['precision']*100:5.2f} R={m['recall']*100:5.2f}  {r['train_seconds']/60:.0f}min")
        elif res.exists():
            r = last_row(res)
            if r:
                print(f"{d.name:22s} run  epoch {r['epoch']:>3s}  mAP50={float(r['metrics/mAP50(B)'])*100:5.2f} "
                      f"loss={float(r['train/box_loss']):.2f}")
        else:
            print(f"{d.name:22s} starting / no results yet")
    print()


if __name__ == "__main__":
    main()
