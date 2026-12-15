"""Rebuild Figures 7-10 of the manuscript from the current experiments.

  fig7  RDD2022 China dataset samples, one panel per class, with ground-truth boxes
  fig8  qualitative comparison on GRDDC2020 (GT / baseline / MSFD / CCM / YOLO11n)
  fig9  qualitative comparison on RDD2022 China (GT / baseline / MSFD / CCM)
  fig10 training curves (recall and mAP@0.5) over 100 epochs, multi-seed mean +- std
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

CODE = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(CODE / ".yolo"))
sys.path.insert(0, str(CODE / "src"))
sys.modules["wandb"] = None

OUT = CODE / "results" / "figures"
# dataset roots (override with GRDDC_DIR / RDD2022_DIR)
GRDDC = Path(os.environ.get("GRDDC_DIR", CODE / "data" / "grddc2020"))
RDD = Path(os.environ.get("RDD2022_DIR", CODE / "data" / "rdd2022_china"))

CLASS_NAMES = {0: "D00", 1: "D10", 2: "D20", 3: "D40"}
COLORS = {0: (60, 220, 60), 1: (60, 200, 255), 2: (255, 160, 60), 3: (255, 80, 200)}


# --------------------------------------------------------------------------- io
def imread_unicode(p: Path) -> np.ndarray | None:
    buf = np.fromfile(str(p), dtype=np.uint8)
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def imwrite_unicode(p: Path, img: np.ndarray) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if ok:
        buf.tofile(str(p))


def load_labels(p: Path):
    out = []
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            q = line.split()
            if len(q) == 5:
                out.append((int(float(q[0])), *map(float, q[1:])))
    return out


def draw_boxes(img, boxes, color_by_class=True, thick=3, labels=True, font_scale=0.6):
    h, w = img.shape[:2]
    for c, cx, cy, bw, bh in boxes:
        x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h)
        x2, y2 = int((cx + bw / 2) * w), int((cy + bh / 2) * h)
        col = COLORS.get(c, (0, 0, 255)) if color_by_class else (0, 0, 255)
        cv2.rectangle(img, (x1, y1), (x2, y2), col, thick)
        if labels:
            txt = CLASS_NAMES.get(c, str(c))
            (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
            ly1 = y1 - th - 6
            if ly1 < 0:  # keep the label inside the panel
                ly1 = y1
                ty = y1 + th + 2
            else:
                ty = y1 - 4
            cv2.rectangle(img, (x1, ly1), (x1 + tw + 6, ly1 + th + 6), col, -1)
            cv2.putText(img, txt, (x1 + 3, ty), cv2.FONT_HERSHEY_SIMPLEX,
                        font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def pad_to_square(img, size):
    h, w = img.shape[:2]
    r = size / max(h, w)
    img = cv2.resize(img, (int(w * r), int(h * r)), interpolation=cv2.INTER_AREA)
    canvas = np.full((size, size, 3), 255, np.uint8)
    y, x = (size - img.shape[0]) // 2, (size - img.shape[1]) // 2
    canvas[y:y + img.shape[0], x:x + img.shape[1]] = img
    return canvas


def tile(rows, titles=None, cols_title=None, hborder=8, vborder=8, bg=255):
    h, w = rows[0][0].shape[:2]
    grid = []
    for r in rows:
        line = []
        for i, im in enumerate(r):
            if i:
                line.append(np.full((h, vborder, 3), bg, np.uint8))
            line.append(im)
        grid.append(np.concatenate(line, axis=1))
        grid.append(np.full((hborder, grid[-1].shape[1], 3), bg, np.uint8))
    return np.concatenate(grid[:-1], axis=0)


# --------------------------------------------------------------------------- fig7
def fig7(size=520, dpi=300):
    """One representative image per class from the RDD2022 China test split."""
    img_dir = RDD / "images" / "test"
    lbl_dir = RDD / "labels" / "test"
    per_class = {}
    for lbl in sorted(lbl_dir.glob("*.txt")):
        for c, *_ in load_labels(lbl):
            per_class.setdefault(c, []).append(lbl)
    panels, names = [], []
    for c in (0, 1, 2, 3):
        cands = per_class.get(c, [])
        if not cands:
            continue
        lbl = cands[len(cands) // 2]
        img = imread_unicode(img_dir / (lbl.stem + ".jpg"))
        if img is None:
            continue
        boxes = [b for b in load_labels(lbl) if b[0] == c]
        im = draw_boxes(img.copy(), boxes, thick=4, font_scale=0.8)
        panels.append(pad_to_square(im, size))
        names.append(CLASS_NAMES[c])
    if not panels:
        raise SystemExit("no RDD2022 samples found")
    cap_h = 34
    capped = []
    for im, nm in zip(panels, names):
        cap = np.full((cap_h, im.shape[1], 3), 255, np.uint8)
        txt = f"({chr(97 + len(capped))}) {nm}"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.putText(cap, txt, ((im.shape[1] - tw) // 2, (cap_h + th) // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
        capped.append(np.concatenate([im, cap], axis=0))
    grid = tile([capped])
    imwrite_unicode(OUT / "fig7_rdd2022_samples.png", grid)
    print("fig7:", len(panels), "panels", names, "->", OUT / "fig7_rdd2022_samples.png")


# --------------------------------------------------------------------------- qualitative
def predict(model_path: Path, images):
    from ultralytics import YOLO

    m = YOLO(str(model_path))
    res = m.predict([str(p) for p in images], imgsz=640, conf=0.25, iou=0.5, verbose=False)
    out = []
    for r in res:
        h, w = r.orig_shape
        b = []
        if r.boxes is not None and len(r.boxes):
            for xyxy, cls in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                x1, y1, x2, y2 = xyxy
                b.append((int(cls), (x1 + x2) / 2 / w, (y1 + y2) / 2 / h,
                          (x2 - x1) / w, (y2 - y1) / h))
        out.append(b)
    return out


def pick_scenes(split_dir: Path, n: int = 3, min_boxes: int = 3, max_area: float = 1.5):
    """Pick informative, visually distinct test images: normal, dark, crowded."""
    imgs = sorted((split_dir / "images" / "test").glob("*.jpg"))
    lbl_dir = split_dir / "labels" / "test"
    stats = []
    for p in imgs[:: max(1, len(imgs) // 300)]:
        im = imread_unicode(p)
        if im is None:
            continue
        boxes = load_labels(lbl_dir / (p.stem + ".txt"))
        if not (min_boxes <= len(boxes) <= 12):
            continue
        hh, ww = im.shape[:2]
        if not (0.6 <= hh / ww <= 1.7):  # avoid extreme aspect (half-empty panels)
            continue
        area = sum(b[3] * b[4] for b in boxes)
        if area > max_area:  # skip images dominated by one huge box
            continue
        stats.append((p, float(im.mean()), len(boxes)))
    if not stats:
        return imgs[:n]

    def pick(key, used):
        for s in sorted(stats, key=key):
            tag = s[0].stem.rsplit("_", 1)[0]
            if s[0] not in used and tag not in {u.stem.rsplit("_", 1)[0] for u in used}:
                used.add(s[0])
                return s[0]
        return None

    used, picks = set(), []
    for key in (lambda s: abs(s[1] - 150), lambda s: s[1], lambda s: -s[2]):
        p = pick(key, used)
        if p is not None:
            picks.append(p)
    for s in stats:
        if len(picks) >= n:
            break
        if s[0] not in used:
            used.add(s[0])
            picks.append(s[0])
    return picks[:n]


def header_strip(titles, width, height=40):
    strip = np.full((height, width, 3), 255, np.uint8)
    step = width // len(titles)
    for i, t in enumerate(titles):
        (tw, th), _ = cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.62, 1)
        x = i * step + (step - tw) // 2
        cv2.putText(strip, t, (max(2, x), (height + th) // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62, (0, 0, 0), 1, cv2.LINE_AA)
    return strip



def crop_rect(img, boxes, margin: float = 0.35):
    h, w = img.shape[:2]
    xs = [((cx - bw / 2) * w, (cx + bw / 2) * w) for _, cx, cy, bw, bh in boxes]
    ys = [((cy - bh / 2) * h, (cy + bh / 2) * h) for _, cx, cy, bw, bh in boxes]
    x1 = min(a for a, _ in xs); x2 = max(b for _, b in xs)
    y1 = min(a for a, _ in ys); y2 = max(b for _, b in ys)
    mw, mh = (x2 - x1) * margin + 8, (y2 - y1) * margin + 8
    x1, y1 = x1 - mw, y1 - mh
    x2, y2 = x2 + mw, y2 + mh
    # force a square window centred on the union so every panel has identical shape
    side = max(x2 - x1, y2 - y1)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    x1, y1, x2, y2 = cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2
    if x1 < 0: x2 -= x1; x1 = 0
    if y1 < 0: y2 -= y1; y1 = 0
    if x2 > w: x1 -= (x2 - w); x2 = w
    if y2 > h: y1 -= (y2 - h); y2 = h
    x1, y1 = max(0, int(x1)), max(0, int(y1))
    return x1, y1, int(min(w, x2)), int(min(h, y2))


def crop_and_remap(img, boxes, rect):
    x1, y1, x2, y2 = rect
    sub = img[y1:y2, x1:x2].copy()
    h, w = (y2 - y1), (x2 - x1)
    out = []
    for c, cx, cy, bw, bh in boxes:
        px, py = cx * img.shape[1], cy * img.shape[0]
        ncx, ncy = (px - x1) / w, (py - y1) / h
        nw, nh = bw * img.shape[1] / w, bh * img.shape[0] / h
        if 0 <= ncx <= 1 and 0 <= ncy <= 1:
            out.append((c, ncx, ncy, nw, nh))
    return sub, out

def fig8_fig9():
    models = {
        "YOLOv8n (baseline)": CODE / "runs" / "base_grddc_s0" / "weights" / "best.pt",
        "YOLO-CCM (MSFD)": CODE / "runs" / "m_grddc_s0" / "weights" / "best.pt",
        "YOLO-CCM (all three)": CODE / "runs" / "ccm_grddc_s0" / "weights" / "best.pt",
        "YOLO11n": CODE / "runs" / "yolo11n_grddc_s0" / "weights" / "best.pt",
    }
    scenes = pick_scenes(GRDDC, 3)
    size = 420
    rows = []
    for p in scenes:
        gt = load_labels(GRDDC / 'labels' / 'test' / (p.stem + '.txt'))
        img = imread_unicode(p)
        rect = crop_rect(img, [max(gt, key=lambda b: b[3] * b[4])], margin=1.2) if gt else (0, 0, img.shape[1], img.shape[0])
        sub, gt_c = crop_and_remap(img, gt, rect)
        row = [pad_to_square(draw_boxes(sub.copy(), gt_c, thick=4, font_scale=0.75), size)]
        for name, wpath in models.items():
            if not wpath.exists():
                row.append(pad_to_square(sub.copy(), size))
                continue
            boxes = predict(wpath, [p])[0]
            _, bx = crop_and_remap(img, boxes, rect)
            row.append(pad_to_square(draw_boxes(sub.copy(), bx, thick=4, font_scale=0.75), size))
        rows.append(row)
    grid = tile(rows, bg=255)
    hdr = header_strip(["(a) Ground truth", "(b) YOLOv8n", "(c) + MSFD", "(d) all three", "(e) YOLO11n"], grid.shape[1])
    grid = np.concatenate([hdr, grid], axis=0)
    imwrite_unicode(OUT / "fig8_qualitative_grddc.png", grid)
    print("fig8 ->", OUT / "fig8_qualitative_grddc.png", [s.name for s in scenes])

    models9 = {
        "YOLOv8n (baseline)": CODE / "runs" / "base_rdd2022_s0" / "weights" / "best.pt",
        "YOLO-CCM (MSFD)": CODE / "runs" / "m_rdd2022_s0" / "weights" / "best.pt",
        "YOLO-CCM (all three)": CODE / "runs" / "ccm_rdd2022_s0" / "weights" / "best.pt",
    }
    scenes9 = pick_scenes(RDD, 3, min_boxes=1, max_area=0.9)
    rows9 = []
    for p in scenes9:
        gt = load_labels(RDD / 'labels' / 'test' / (p.stem + '.txt'))
        img = imread_unicode(p)
        rect = crop_rect(img, [max(gt, key=lambda b: b[3] * b[4])], margin=1.2) if gt else (0, 0, img.shape[1], img.shape[0])
        sub, gt_c = crop_and_remap(img, gt, rect)
        row = [pad_to_square(draw_boxes(sub.copy(), gt_c, thick=4, font_scale=0.75), size)]
        for name, wpath in models9.items():
            if not wpath.exists():
                row.append(pad_to_square(sub.copy(), size))
                continue
            boxes = predict(wpath, [p])[0]
            _, bx = crop_and_remap(img, boxes, rect)
            row.append(pad_to_square(draw_boxes(sub.copy(), bx, thick=4, font_scale=0.75), size))
        rows9.append(row)
    grid9 = tile(rows9, bg=255)
    hdr9 = header_strip(["(a) Ground truth", "(b) YOLOv8n", "(c) + MSFD", "(d) all three"], grid9.shape[1])
    imwrite_unicode(OUT / "fig9_qualitative_rdd2022.png", np.concatenate([hdr9, grid9], axis=0))
    print("fig9 ->", OUT / "fig9_qualitative_rdd2022.png", [s.name for s in scenes9])


# --------------------------------------------------------------------------- fig10
def fig10():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def series(prefix):
        curves = []
        for d in sorted((CODE / "runs").glob(f"{prefix}_s*")):
            f = d / "results.csv"
            if not f.exists():
                continue
            rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f.open(encoding="utf-8"))]
            if not rows:
                continue
            ep = np.array([int(float(r["epoch"])) for r in rows])
            rec = np.array([float(r["metrics/recall(B)"]) for r in rows])
            m50 = np.array([float(r["metrics/mAP50(B)"]) for r in rows])
            if len(ep) >= 95:  # only runs that completed the 100-epoch budget
                curves.append((ep, rec, m50))
        return curves

    groups = {
        "YOLOv8n (baseline)": series("base_grddc"),
        "YOLO-CCM (MSFD)": series("m_grddc"),
        "YOLO-CCM (all three)": series("ccm_grddc"),
    }
    colors = {"YOLOv8n (baseline)": "#4C72B0", "YOLO-CCM (MSFD)": "#DD8452", "YOLO-CCM (all three)": "#55A868"}

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), dpi=300)
    for name, curves in groups.items():
        if not curves:
            continue
        n = min(len(c[0]) for c in curves)
        ep = curves[0][0][:n]
        for ax, idx in ((axes[0], 1), (axes[1], 2)):
            arr = np.stack([c[idx][:n] for c in curves])
            ax.plot(ep, arr.mean(0), label=f"{name} (n={len(curves)})", color=colors[name], lw=1.6)
            if len(curves) > 1:
                ax.fill_between(ep, arr.mean(0) - arr.std(0), arr.mean(0) + arr.std(0),
                                color=colors[name], alpha=0.18, lw=0)
    for ax, ylab in zip(axes, ["Recall", "mAP@0.5"]):
        ax.set_xlabel("epoch")
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3, lw=0.5)
        ax.legend(fontsize=7, frameon=False)
        ax.tick_params(labelsize=7)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_title("(a) Recall", fontsize=9)
    axes[1].set_title("(b) mAP@0.5", fontsize=9)
    fig.suptitle("GRDDC2020 (Japan), 100 epochs, mean ± std over seeds", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig10_training_curves.png")
    print("fig10 ->", OUT / "fig10_training_curves.png")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", default="all", choices=["7", "8", "9", "10", "all"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.which in ("7", "all"):
        fig7()
    if a.which in ("8", "9", "all"):
        fig8_fig9()
    if a.which in ("10", "all"):
        fig10()


if __name__ == "__main__":
    main()
