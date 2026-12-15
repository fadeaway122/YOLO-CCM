"""Wait for the current training to finish, then continue with the next queue.

Used so the machine keeps working unattended:
  * waits until <sentinel result.json> exists, or no python training process is alive
  * then launches run_matrix with the remaining plan (completed jobs are skipped)
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
PY = sys.executable


def training_alive() -> bool:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -like '*train.py*' } | Measure-Object).Count"],
        capture_output=True, text=True,
    )
    try:
        return int(out.stdout.strip()) > 0
    except Exception:
        return True


def main() -> None:
    sentinel = CODE / "runs" / "ccm_grddc_s0" / "result.json"
    plan = CODE / "plans" / "run_rest.json"
    deadline = time.time() + 8 * 3600
    log = CODE / "logs" / "watchdog.log"

    def note(msg: str) -> None:
        with log.open("a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {msg}\n")
        print(msg, flush=True)

    note("watchdog started")
    while time.time() < deadline:
        if sentinel.exists():
            note("ccm finished, starting remaining queue")
            break
        if not training_alive():
            note("no training process and no result -> starting remaining queue anyway")
            break
        time.sleep(60)
    else:
        note("timeout reached, starting remaining queue")

    time.sleep(20)
    with (CODE / "logs" / "run_rest.out").open("a", encoding="utf-8") as out:
        subprocess.run([PY, str(CODE / "src" / "run_matrix.py"), "--plan", str(plan)],
                       cwd=CODE, stdout=out, stderr=subprocess.STDOUT)
    note("remaining queue finished")


if __name__ == "__main__":
    main()
