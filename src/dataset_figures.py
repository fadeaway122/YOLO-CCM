"""Dataset figures for the revised manuscript: class frequency + box-size/area histograms."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CODE = Path(__file__).resolve().parents[1]


def scan(dataset: Path, names: dict[int, str]):
    cls = Counter()
    areas, widths, heights = [], [], []
    for split in ("train", "val", "test"):
        for lbl in (dataset / "labels" / split).glob("*.txt"):
            for line in lbl.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) != 5:
                    continue
                c = int(float(p[0]))
                w, h = float(p[3]), float(p[4])
                cls[names.get(c, str(c))] += 1
                areas.append(w * h * 640 * 640)  # in pixels^2 at 640 input
                widths.append(w * 640)
                heights.append(h * 640)
    return cls, np.array(areas), np.array(widths), np.array(heights)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default="results/figures")
    ap.add_argument("--tag", default=None)
    a = ap.parse_args()
    ds = (CODE / a.dataset).resolve()
    man = json.loads((ds / "manifest.json").read_text(encoding="utf-8")) if (ds / "manifest.json").exists() else {}
    names = {i: n for i, n in enumerate(man.get("classes", ["D00", "D10", "D20", "D40"]))}
    tag = a.tag or ds.name

    cls, areas, w, h = scan(ds, names)
    out = (CODE / a.out)
    out.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), dpi=200)
    ks = list(cls.keys())
    ax[0].bar(ks, [cls[k] for k in ks], color="#4C72B0")
    ax[0].set_ylabel("instances")
    ax[0].set_title(f"{tag}: class distribution")
    ax[0].tick_params(axis="x", rotation=30)

    ax[1].hist(np.sqrt(areas), bins=60, color="#DD8452")
    ax[1].set_xlabel("sqrt(box area) at 640 px")
    ax[1].set_ylabel("boxes")
    ax[1].set_title(f"{tag}: box size distribution")
    fig.tight_layout()
    p1 = out / f"dataset_stats_{tag}.png"
    fig.savefig(p1)
    print("saved", p1)

    stats = {
        "dataset": tag,
        "instances": int(sum(cls.values())),
        "class_counts": dict(cls),
        "area_px_p50": float(np.percentile(areas, 50)),
        "area_px_p90": float(np.percentile(areas, 90)),
        "small_ratio_lt32px_side": float(np.mean(np.sqrt(areas) < 32)),
    }
    (out / f"dataset_stats_{tag}.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
