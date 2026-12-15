"""Sequential experiment runner: builds the run queue, skips finished runs, logs everything.

  python src/run_matrix.py --plan plans/ablation_grddc.json --dry-run
  python src/run_matrix.py --plan plans/ablation_grddc.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
PY = sys.executable
RUNS = CODE / "runs"
LOGS = CODE / "logs"


def run(cmd: list[str], log: Path) -> int:
    LOGS.mkdir(exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with log.open("a", encoding="utf-8") as f:
        f.write(f"\n=== {' '.join(cmd)}\n")
        f.flush()
        p = subprocess.run(cmd, cwd=CODE, stdout=f, stderr=subprocess.STDOUT)
        f.write(f"=== exit {p.returncode} after {time.time()-t0:.0f}s\n")
    return p.returncode


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--retries", type=int, default=2)
    a = ap.parse_args()

    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    epochs = a.epochs or plan.get("epochs", 150)
    done = skipped = failed = 0

    for job in plan["jobs"]:
        name = job["name"]
        if (RUNS / name / "result.json").exists() and not job.get("force"):
            print(f"[skip] {name}")
            skipped += 1
            continue
        resume = (RUNS / name / "weights" / "last.pt").exists() and not job.get("force")
        if resume:
            cmd = [PY, str(CODE / "src" / "train.py"), "--name", name, "--resume"]
        else:
            cmd = [PY, str(CODE / "src" / "train.py"), "--data", job["data"], "--seed", str(job["seed"]),
                   "--name", name, "--epochs", str(epochs), "--batch", str(plan.get("batch", 16))]
            if job.get("cfg"):
                cmd += ["--cfg", job["cfg"]]
            else:
                cmd += ["--weights", job["weights"]]
        if job.get("extra"):
            cmd += job["extra"]
        print(f"[run ] {name}")
        if a.dry_run:
            print("       ", " ".join(cmd))
            continue
        rc = run(cmd, LOGS / f"{name}.log")
        for attempt in range(a.retries):
            if rc == 0:
                break
            print(f"[retry] {name} attempt {attempt + 2}")
            time.sleep(60)
            rc = run(cmd, LOGS / f"{name}.log")
        if rc == 0:
            done += 1
        else:
            failed += 1
            print(f"[fail] {name} rc={rc}")

    print(f"\nfinished: {done} run, {skipped} skipped, {failed} failed")


if __name__ == "__main__":
    main()
