"""Build YOLO-format datasets for the YOLO-CCM revision.

Handles
  * RDD2020 / GRDDC2020 (PASCAL VOC xml, train.tar.gz)
  * RDD2022 (PASCAL VOC xml, China MotorBike + Drone)
  * SVRDD (already YOLO format, train/valid/test lists)

Produces clip-based (sequence) splits instead of a plain random split, plus a
crack-only variant that drops non-crack classes (potholes / repaired regions).

Usage
  python src/prepare_datasets.py rdd2020  --country japan --ratio 7:2:1 --clip 10 --seed 0
  python src/prepare_datasets.py rdd2022  --ratio 8:1:1 --clip 10 --seed 0
  python src/prepare_datasets.py svrdd
"""
from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
RAW = CODE / "data" / "_raw"
OUT = CODE / "data"

RDD_CLASSES = ["D00", "D10", "D20", "D40"]  # longitudinal, transverse, alligator, pothole
CRACK_CLASSES = ["D00", "D10", "D20"]


# ----------------------------------------------------------------------------- utils
def unarchive(path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if path.suffixes[-2:] == [".tar", ".gz"] or path.suffix == ".tgz":
        with tarfile.open(path) as tf:
            tf.extractall(dest)
    elif path.suffix == ".zip":
        with zipfile.ZipFile(path) as zf:
            zf.extractall(dest)
    else:
        raise SystemExit(f"unsupported archive: {path}")


def find_pairs(root: Path):
    """Return [(image_path, xml_path_or_None)] by matching file stems."""
    imgs = {}
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG"):
        for p in root.rglob(ext):
            imgs[p.stem] = p
    xmls = {}
    for p in root.rglob("*.xml"):
        xmls[p.stem] = p
    pairs = [(imgs[s], xmls.get(s)) for s in sorted(imgs)]
    return pairs


def read_voc(xml_path: Path):
    """-> (width, height, [(name, x1, y1, x2, y2)])"""
    import xml.etree.ElementTree as ET

    t = ET.parse(xml_path).getroot()
    size = t.find("size")
    w = int(float(size.findtext("width", "0")))
    h = int(float(size.findtext("height", "0")))
    boxes = []
    for o in t.findall("object"):
        name = (o.findtext("name") or "").strip()
        b = o.find("bndbox")
        if b is None:
            continue
        x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        boxes.append((name, x1, y1, x2, y2))
    return w, h, boxes


def clip_key(stem: str, clip: int) -> str:
    """Group consecutive frames: Japan_000123 -> clip id 12 when clip=10."""
    m = re.search(r"(\d+)$", stem)
    if not m:
        return stem
    return f"{stem[: m.start()]}{int(m.group(1)) // clip:06d}"


def write_yolo_dataset(
    name: str,
    pairs,
    ratio: tuple[int, int, int],
    clip: int,
    seed: int,
    class_map: dict[str, int],
    source_note: str,
    keep_empty: bool = False,
) -> Path:
    """Create data/<name>/images/{train,val,test} + labels + data yaml."""
    root = OUT / name
    if root.exists():
        shutil.rmtree(root)
    for sub in ("train", "val", "test"):
        (root / "images" / sub).mkdir(parents=True, exist_ok=True)
        (root / "labels" / sub).mkdir(parents=True, exist_ok=True)

    # group clips
    groups = defaultdict(list)
    for img, xml in pairs:
        groups[clip_key(img.stem, clip)].append((img, xml))
    keys = sorted(groups)
    rng = random.Random(seed)
    rng.shuffle(keys)
    n = len(keys)
    n_tr = int(round(n * ratio[0] / sum(ratio)))
    n_va = int(round(n * ratio[1] / sum(ratio)))
    split_of = {}
    for i, k in enumerate(keys):
        split_of[k] = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")

    stats = {"train": [0, 0], "val": [0, 0], "test": [0, 0]}  # images, instances
    dropped = 0
    for key, items in groups.items():
        split = split_of[key]
        for img, xml in items:
            if xml is None:
                dropped += 1
                continue
            w, h, boxes = read_voc(xml)
            if w <= 0 or h <= 0:
                dropped += 1
                continue
            lines = []
            for cls, x1, y1, x2, y2 in boxes:
                if cls not in class_map:
                    continue
                cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
                bw, bh = (x2 - x1) / w, (y2 - y1) / h
                if bw <= 0 or bh <= 0:
                    continue
                lines.append(f"{class_map[cls]} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            if not lines and not keep_empty:
                continue
            dst_img = root / "images" / split / img.name
            dst_lbl = root / "labels" / split / (img.stem + ".txt")
            try:
                dst_img.hardlink_to(img)
            except OSError:
                shutil.copy2(img, dst_img)
            dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
            stats[split][0] += 1
            stats[split][1] += len(lines)

    names = [k for k, _ in sorted(class_map.items(), key=lambda kv: kv[1])]
    yml = root / f"{name}.yaml"
    yml.write_text(
        f"# {source_note}\n"
        f"path: {root.as_posix()}\n"
        f"train: images/train\nval: images/val\ntest: images/test\n"
        f"names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)),
        encoding="utf-8",
    )
    manifest = {
        "name": name,
        "source": source_note,
        "classes": names,
        "clip": clip,
        "seed": seed,
        "ratio": ratio,
        "splits": {k: {"images": v[0], "instances": v[1]} for k, v in stats.items()},
        "clips": {k: v for k, v in sorted({s: sum(1 for kk in keys if split_of[kk] == s) for s in ("train", "val", "test")}.items())},
        "dropped_no_annotation": dropped,
        "total_clips": n,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest["splits"], indent=2))
    print(f"clips: {manifest['clips']}  dropped: {dropped}  -> {yml}")
    return yml


# ----------------------------------------------------------------------------- datasets
def prepare_rdd2020(args) -> None:
    # accepts the extracted layout: <root>/train/<Country>/images + annotations/xmls
    root = RAW / "GRDDC2020_train"
    if not root.exists():
        raise SystemExit(f"missing {root}")
    pairs = find_pairs(root)
    if args.country == "japan":
        pairs = [p for p in pairs if p[0].stem.lower().startswith("japan")]
    elif args.country != "all":
        pairs = [p for p in pairs if p[0].stem.lower().startswith(args.country)]
    if args.classes:
        names = [c.strip() for c in args.classes.split(",")]
    else:
        names = CRACK_CLASSES if args.crack_only else RDD_CLASSES
    class_map = {c: i for i, c in enumerate(names)}
    name = f"grddc2020{'_crack' if args.crack_only else ''}{'' if args.country == 'japan' else '_' + args.country}"
    write_yolo_dataset(
        name, pairs, tuple(int(x) for x in args.ratio.split(":")), args.clip, args.seed,
        class_map, f"GRDDC2020/RDD2020 ({args.country}), clip-based split, classes={names}",
        keep_empty=args.keep_empty,
    )


def prepare_rdd2022(args) -> None:
    zips = sorted(RAW.glob("RDD2022*.zip")) + sorted(RAW.glob("RDD2022_China*.zip"))
    if not zips:
        raise SystemExit(f"no RDD2022 archives in {RAW}")
    ext = OUT / "_extract" / "rdd2022"
    if not ext.exists():
        for z in zips:
            unarchive(z, ext)
    pairs = find_pairs(ext)
    class_map = {c: i for i, c in enumerate(CRACK_CLASSES if args.crack_only else RDD_CLASSES)}
    name = f"rdd2022_china{'_crack' if args.crack_only else ''}"
    write_yolo_dataset(
        name, pairs, tuple(int(x) for x in args.ratio.split(":")), args.clip, args.seed,
        class_map, "RDD2022 China (MotorBike + Drone), clip-based split",
    )


def prepare_svrdd(_args) -> None:
    arch = RAW / "SVRDD_YOLO.zip"
    if not arch.exists():
        raise SystemExit(f"missing {arch}")
    ext = OUT / "_extract" / "svrdd"
    if not ext.exists():
        unarchive(arch, ext)
    # keep the official split, just normalise the layout
    root = OUT / "svrdd"
    if root.exists():
        shutil.rmtree(root)
    src_root = next(p for p in ext.rglob("data.yaml")).parent if list(ext.rglob("data.yaml")) else ext
    shutil.copytree(src_root, root, dirs_exist_ok=True)
    print("SVRDD copied to", root, "data.yaml:", src_root / "data.yaml")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", choices=["rdd2020", "rdd2022", "svrdd"])
    ap.add_argument("--ratio", default="7:2:1")
    ap.add_argument("--clip", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--country", default="japan")
    ap.add_argument("--classes", default="")
    ap.add_argument("--crack-only", action="store_true")
    ap.add_argument("--keep-empty", action="store_true")
    a = ap.parse_args()
    {"rdd2020": prepare_rdd2020, "rdd2022": prepare_rdd2022, "svrdd": prepare_svrdd}[a.dataset](a)


if __name__ == "__main__":
    main()
