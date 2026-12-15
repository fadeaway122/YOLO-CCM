"""Cross-dataset evaluation: map the target dataset's classes onto the source model's classes.

  python src/eval_cross.py --weights runs/ccm_rdd2022_s0/weights/best.pt \
      --src data/svrdd --map configs/svrdd_to_rdd2022.json --name ccm_svrdd
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(CODE / ".yolo"))
sys.path.insert(0, str(CODE / "src"))
sys.modules["wandb"] = None

import torch  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--src", required=True, help="YOLO dataset dir (with images/ and labels/)")
    ap.add_argument("--map", required=True, help="json {'target_class_id': 'source_class_name'}")
    ap.add_argument("--out", default="data/_cross")
    ap.add_argument("--name", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    mapping = json.loads(Path(a.map).read_text(encoding="utf-8"))
    src = (CODE / a.src).resolve()
    out = (CODE / a.out / a.name).resolve()
    if out.exists():
        shutil.rmtree(out)
    for s in ("images", "labels"):
        for sp in ("train", "val", "test"):
            (out / s / sp).mkdir(parents=True, exist_ok=True)

    # remap every split listed in the source dataset (val/test only are needed, do all)
    n_written = 0
    for split in ("val", "test", "train"):
        img_dir = src / "images" / split
        lbl_dir = src / "labels" / split
        if not img_dir.exists():
            continue
        for img in sorted(img_dir.iterdir()):
            if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            lbl = lbl_dir / (img.stem + ".txt")
            if not lbl.exists():
                continue
            rows = []
            for line in lbl.read_text(encoding="utf-8").splitlines():
                p = line.split()
                if len(p) != 5:
                    continue
                c = str(int(float(p[0])))
                if c in mapping:
                    rows.append(f"{mapping[c]} " + " ".join(p[1:]))
            (out / "images" / split / img.name).hardlink_to(img.resolve())
            (out / "labels" / split / (img.stem + ".txt")).write_text("\n".join(rows) + "\n", encoding="utf-8")
            n_written += 1
    print(f"remapped {n_written} images -> {out}")

    names = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
    yml = out / f"{a.name}.yaml"
    yml.write_text(
        f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        + "names:\n" + "".join(f"  {i}: {n}\n" for i, n in names.items()),
        encoding="utf-8",
    )

    from ultralytics import YOLO

    m = YOLO(a.weights)
    res = {}
    for split in ("val", "test"):
        if not (out / "images" / split).exists() or not any((out / "images" / split).iterdir()):
            continue
        met = m.val(data=str(yml), split=split, imgsz=a.imgsz, plots=True,
                    project=str(CODE / "runs_cross"), name=f"{a.name}_{split}", exist_ok=True)
        res[split] = {
            "mAP50": float(met.box.map50),
            "mAP50_95": float(met.box.map),
            "precision": float(met.box.mp),
            "recall": float(met.box.mr),
            "per_class_map50": [float(x) for x in met.box.ap50],
        }
        print(split, json.dumps(res[split], indent=2))

    outp = CODE / "results" / "cross" / f"{a.name}.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
