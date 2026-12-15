"""Build the RDD2022 China subset with a clip-based split (the official split leaks)."""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
RAW = CODE / "data" / "_raw" / "RDD2022" / "RDD2022"
OUT = CODE / "data"

NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", default="8:1:1")
    ap.add_argument("--clip", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prefix", default="China")
    ap.add_argument("--name", default="rdd2022_china")
    a = ap.parse_args()

    pairs = []
    for split in ("train", "val"):
        for img in sorted((RAW / "images" / split).glob(f"{a.prefix}*")):
            lbl = RAW / "labels" / split / (img.stem + ".txt")
            if lbl.exists():
                pairs.append((img, lbl))
    print(f"found {len(pairs)} {a.prefix} images")

    # group into clips of `a.clip` consecutive frames
    groups = defaultdict(list)
    for img, lbl in pairs:
        stem = img.stem
        head, _, num = stem.rpartition("_")
        key = f"{head}_{int(num) // a.clip:06d}" if num.isdigit() else stem
        groups[key].append((img, lbl))

    keys = sorted(groups)
    rng = random.Random(a.seed)
    rng.shuffle(keys)
    n = len(keys)
    r = [int(x) for x in a.ratio.split(":")]
    n_tr = int(round(n * r[0] / sum(r)))
    n_va = int(round(n * r[1] / sum(r)))
    split_of = {k: ("train" if i < n_tr else "val" if i < n_tr + n_va else "test") for i, k in enumerate(keys)}

    root = OUT / a.name
    if root.exists():
        shutil.rmtree(root)
    for s in ("train", "val", "test"):
        (root / "images" / s).mkdir(parents=True, exist_ok=True)
        (root / "labels" / s).mkdir(parents=True, exist_ok=True)

    stats = {s: [0, 0] for s in ("train", "val", "test")}
    dropped = 0
    for key, items in groups.items():
        s = split_of[key]
        for img, lbl in items:
            lines = [ln for ln in lbl.read_text(encoding="utf-8").splitlines() if len(ln.split()) == 5]
            # drop invalid boxes
            keep = []
            for ln in lines:
                c, x, y, w, h = ln.split()
                if float(w) > 0 and float(h) > 0 and 0 <= float(x) <= 1 and 0 <= float(y) <= 1:
                    keep.append(f"{int(float(c))} {x} {y} {w} {h}")
                else:
                    dropped += 1
            dst_img = root / "images" / s / img.name
            dst_lbl = root / "labels" / s / (img.stem + ".txt")
            try:
                dst_img.hardlink_to(img)
            except OSError:
                shutil.copy2(img, dst_img)
            dst_lbl.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8")
            stats[s][0] += 1
            stats[s][1] += len(keep)

    yml = root / f"{a.name}.yaml"
    yml.write_text(
        f"# RDD2022 {a.prefix} subset, clip-based split (clip={a.clip}, seed={a.seed})\n"
        f"path: {root.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n" + "".join(f"  {i}: {n_}\n" for i, n_ in NAMES.items()),
        encoding="utf-8",
    )
    manifest = {
        "name": a.name, "source": f"RDD2022 {a.prefix}", "clip": a.clip, "seed": a.seed,
        "ratio": a.ratio, "total_clips": n, "dropped_invalid_boxes": dropped,
        "splits": {k: {"images": v[0], "instances": v[1]} for k, v in stats.items()},
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["splits"], indent=2))
    print("dropped invalid boxes:", dropped, "->", yml)


if __name__ == "__main__":
    main()
