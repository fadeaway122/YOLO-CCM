"""Dataset sanity check: pairing, label validity, class stats, resolutions, duplicate leakage."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

CODE = Path(__file__).resolve().parents[1]
RAW = CODE / "data" / "_raw"
OUT = CODE / "data" / "_check"


def quick_hash(p: Path) -> str:
    h = hashlib.md5()
    with p.open("rb") as f:
        h.update(f.read(65536))
    h.update(str(p.stat().st_size).encode())
    return h.hexdigest()


def check_yolo_split(images: list[Path], labels: list[Path], names: dict[int, str], tag: str):
    img_by_stem = {p.stem: p for p in images}
    lbl_by_stem = {p.stem: p for p in labels}
    missing_lbl = sorted(set(img_by_stem) - set(lbl_by_stem))
    orphan_lbl = sorted(set(lbl_by_stem) - set(img_by_stem))

    cls = Counter()
    bad = Counter()
    inst = 0
    per_img = []
    areas = []
    resolutions = Counter()
    unreadable = []
    rng = random.Random(0)
    sample = images if len(images) <= 4000 else rng.sample(images, 4000)

    for p in sample:
        try:
            with Image.open(p) as im:
                resolutions[f"{im.width}x{im.height}"] += 1
        except Exception:
            unreadable.append(p.name)

    for stem, lp in lbl_by_stem.items():
        try:
            txt = lp.read_text(encoding="utf-8").strip()
        except Exception:
            bad["unreadable_label"] += 1
            continue
        if not txt:
            per_img.append(0)
            continue
        n = 0
        for line in txt.splitlines():
            parts = line.split()
            if len(parts) < 5:
                bad["malformed_row"] += 1
                continue
            try:
                c = int(float(parts[0]))
                x, y, w, h = (float(v) for v in parts[1:5])
            except ValueError:
                bad["non_numeric"] += 1
                continue
            if c not in names:
                bad[f"class_out_of_range({c})"] += 1
            if not (0 <= x <= 1 and 0 <= y <= 1):
                bad["center_out_of_range"] += 1
            if w <= 0 or h <= 0:
                bad["nonpositive_wh"] += 1
            if x - w / 2 < -0.01 or y - h / 2 < -0.01 or x + w / 2 > 1.01 or y + h / 2 > 1.01:
                bad["box_outside_image"] += 1
            cls[names.get(c, c)] += 1
            areas.append(w * h)
            n += 1
            inst += 1
        per_img.append(n)

    return {
        "tag": tag,
        "images": len(images),
        "labels": len(labels),
        "missing_labels": missing_lbl[:10],
        "n_missing_labels": len(missing_lbl),
        "orphan_labels": orphan_lbl[:10],
        "n_orphan_labels": len(orphan_lbl),
        "instances": inst,
        "class_counts": dict(cls.most_common()),
        "label_problems": dict(bad),
        "instances_per_image_mean": round(float(np.mean(per_img)), 3) if per_img else 0,
        "empty_label_files": sum(1 for v in per_img if v == 0),
        "images_per_label_max": int(max(per_img)) if per_img else 0,
        "box_area_pct": {
            "p10": round(float(np.percentile(areas, 10)), 5) if areas else None,
            "p50": round(float(np.percentile(areas, 50)), 5) if areas else None,
            "p90": round(float(np.percentile(areas, 90)), 5) if areas else None,
        },
        "small_object_ratio(<0.01)": round(float(np.mean([a < 0.01 for a in areas])), 4) if areas else None,
        "resolutions_top": resolutions.most_common(5),
        "n_distinct_resolutions": len(resolutions),
        "sampled_for_resolution": len(sample),
        "unreadable_images": unreadable[:10],
        "n_unreadable": len(unreadable),
    }


def dup_report(images: list[Path], tag: str):
    hashes = defaultdict(list)
    for p in images:
        try:
            hashes[quick_hash(p)].append(p.name)
        except Exception:
            pass
    dups = {h: v for h, v in hashes.items() if len(v) > 1}
    return {"tag": tag, "n_images": len(images), "n_duplicate_groups": len(dups),
            "example": list(dups.items())[:3]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["grddc", "rdd2022", "svrdd", "all"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    reports = []

    if a.dataset in ("grddc", "all"):
        root = RAW / "GRDDC2020_train" / "GRDDC2020_train" / "train"
        for country in ("Japan", "India", "Czech"):
            d = root / country
            imgs = sorted((d / "images").glob("*.jpg")) + sorted((d / "images").glob("*.png"))
            lbls = sorted((d / "annotations" / "xmls").glob("*.xml"))
            reports.append({"country": country, "images": len(imgs), "xml": len(lbls)})
        print(json.dumps(reports, indent=2))

    if a.dataset in ("rdd2022", "all"):
        root = RAW / "RDD2022" / "RDD2022"
        names = {0: "D00", 1: "D10", 2: "D20", 3: "D40", 4: "D43", 5: "D44", 6: "D50", 7: "D0w0"}
        all_imgs = []
        for split in ("train", "val"):
            imgs = sorted((root / "images" / split).glob("*.*"))
            lbls = sorted((root / "labels" / split).glob("*.txt"))
            all_imgs += imgs
            r = check_yolo_split(imgs, lbls, names, f"RDD2022/{split}")
            reports.append(r)
            print(json.dumps(r, indent=2, ensure_ascii=False))
        print(json.dumps(dup_report(all_imgs, "RDD2022"), indent=2))

    if a.dataset in ("svrdd", "all"):
        root = RAW / "SVRDD_YOLO" / "SVRDD_YOLO"
        names = {i: f"c{i}" for i in range(7)}
        for split in ("train", "val", "test"):
            lst = (root / f"{split}.txt").read_text(encoding="utf-8").splitlines()
            imgs, lbls = [], []
            for line in lst:
                p = root / line.replace("/", "\\")
                if p.exists():
                    imgs.append(p)
                    lp = Path(str(p).replace("\\images\\", "\\labels\\")).with_suffix(".txt")
                    if lp.exists():
                        lbls.append(lp)
            r = check_yolo_split(imgs, lbls, names, f"SVRDD/{split}")
            reports.append(r)
            print(json.dumps(r, indent=2, ensure_ascii=False))

    (OUT / f"check_{a.dataset}.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print("saved", OUT / f"check_{a.dataset}.json")


if __name__ == "__main__":
    main()
