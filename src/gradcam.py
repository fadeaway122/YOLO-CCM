"""Grad-CAM visualisation of the P5 features (Fig. 11 replacement, R7-9).

Settings (to be stated in the manuscript): Grad-CAM on the P5 feature map produced by
the last neck block (layer index 21), gradients averaged over the channel dimension,
ReLU applied to the weighted sum, bilinearly upsampled to the input resolution.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

CODE = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(CODE / ".yolo"))
sys.path.insert(0, str(CODE / "src"))
sys.modules["wandb"] = None

P5_LAYER = 21


class GraderCAM:
    def __init__(self, model, layer_idx: int = P5_LAYER):
        self.model = model
        self.layer = model.model[layer_idx]
        self.act = None
        self.grad = None
        self.layer.register_forward_hook(self._fwd)
        self.layer.register_full_backward_hook(self._bwd)

    def _fwd(self, m, i, o):
        self.act = o

    def _bwd(self, m, gi, go):
        self.grad = go[0]

    def __call__(self, x):
        self.model.zero_grad()
        out = self.model(x)
        preds = out[0] if isinstance(out, tuple) else out
        score = preds[..., 4:].max()
        score.backward()
        w = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.act).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-9)
        return cam


def letterbox(im, new=640, color=(114, 114, 114)):
    h, w = im.shape[:2]
    r = min(new / h, new / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    resized = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new, new, 3), color, np.uint8)
    top, left = (new - nh) // 2, (new - nw) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, (left, top)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    a = ap.parse_args()

    from ultralytics import YOLO

    model = YOLO(a.weights).model.float()
    model.requires_grad_(True)  # ultralytics loads inference weights frozen
    model.eval()
    cam = GraderCAM(model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = ["ground truth", "Grad-CAM"]
    tiles = []

    for i, p in enumerate(a.images):
        buf = np.fromfile(p, dtype=np.uint8) if Path(p).exists() else None
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR) if buf is not None else None
        if img is None:
            print("skip", p)
            continue
        lb, r, (l, t) = letterbox(img)
        x = torch.from_numpy(lb[:, :, ::-1].copy()).permute(2, 0, 1)[None].float() / 255.0
        heat = cam(x)
        hm = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(lb, 0.55, hm, 0.45, 0)
        # draw GT boxes if given
        gt = lb.copy()
        if i < len(a.labels) and Path(a.labels[i]).exists():
            hh, ww = img.shape[:2]
            for line in Path(a.labels[i]).read_text().splitlines():
                q = line.split()
                if len(q) != 5:
                    continue
                xc, yc, bw, bh = (float(v) for v in q[1:])
                x1 = int((xc - bw / 2) * ww * r + l)
                y1 = int((yc - bh / 2) * hh * r + t)
                x2 = int((xc + bw / 2) * ww * r + l)
                y2 = int((yc + bh / 2) * hh * r + t)
                cv2.rectangle(gt, (x1, y1), (x2, y2), (0, 0, 255), 2)
        tiles.append(np.concatenate([gt, overlay], axis=1))
        cv2.imwrite(str(out / f"gradcam_{i:02d}.png"), np.concatenate([gt, overlay], axis=1))
        print("wrote", out / f"gradcam_{i:02d}.png")

    if tiles:
        grid = np.concatenate(tiles, axis=0)
        cv2.imwrite(str(out / "gradcam_grid.png"), grid)
        print("wrote", out / "gradcam_grid.png")


if __name__ == "__main__":
    main()
