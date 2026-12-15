"""Pre-decode every image of a YOLO dataset into a .npy next to it.

Ultralytics' `load_image` transparently loads `<stem>.npy` when it exists, which
turns the per-epoch JPEG decode on a spinning disk into a sequential memmap read.
Single process on purpose: OpenCV's threaded/pooled decode OOMs on this machine.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(1)

CODE = Path(__file__).resolve().parents[1]


def convert(split_dir: Path, force: bool = False) -> tuple[int, int, int]:
    ok = skipped = failed = 0
    files = sorted([p for p in split_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    for i, p in enumerate(files):
        npy = p.with_suffix(".npy")
        if npy.exists() and not force:
            skipped += 1
            continue
        buf = np.fromfile(str(p), dtype=np.uint8)  # cv2.imread cannot open non-ASCII paths on Windows
        im = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if im is None:
            failed += 1
            continue
        np.save(npy, im)
        ok += 1
        if (i + 1) % 500 == 0:
            print(f"  {split_dir.name}: {i+1}/{len(files)}", flush=True)
    return ok, skipped, failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="dataset root, e.g. data/grddc2020")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    root = (CODE / a.dataset).resolve()
    total = [0, 0, 0]
    for split in ("train", "val", "test"):
        d = root / "images" / split
        if not d.exists():
            continue
        ok, sk, bad = convert(d, a.force)
        print(f"{split}: converted={ok} skipped={sk} failed={bad}", flush=True)
        total = [total[0] + ok, total[1] + sk, total[2] + bad]
    print(f"TOTAL converted={total[0]} skipped={total[1]} failed={total[2]}")


if __name__ == "__main__":
    main()
