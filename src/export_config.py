"""Export a layer-by-layer configuration table (R7-2 per-layer parameters + R7-6 architecture table)."""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(CODE / ".yolo"))
sys.path.insert(0, str(CODE / "src"))

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

from patch_ultralytics import install  # noqa: E402


def describe(layer) -> dict:
    """Best-effort (in_ch, out_ch, kernel, stride, groups) for one parsed layer."""
    info = {"in_ch": "", "out_ch": "", "kernel": "", "stride": "", "groups": ""}
    target = layer[0] if hasattr(layer, "__len__") and not hasattr(layer, "forward") else layer

    def conv_of(mod):
        if isinstance(mod, nn.Conv2d):
            return mod
        if hasattr(mod, "conv") and isinstance(mod.conv, nn.Conv2d):
            return mod.conv
        return None

    c = conv_of(target)
    if c is not None:
        info.update(in_ch=c.in_channels, out_ch=c.out_channels,
                    kernel="x".join(map(str, c.kernel_size)),
                    stride="x".join(map(str, c.stride)), groups=c.groups)
        return info

    # ultralytics blocks with cv1/cv2 (C2f, C2f_EMSC, SPPF, ...)
    if hasattr(target, "cv1") and hasattr(target, "cv2"):
        a, b = conv_of(target.cv1), conv_of(target.cv2)
        if a is not None and b is not None:
            info.update(in_ch=a.in_channels, out_ch=b.out_channels, kernel="-", stride="-")
            return info
    # CGBlock: residual alignment carries the layer in/out
    if hasattr(target, "h") and isinstance(target.h, nn.Sequential):
        h = conv_of(target.h[0])
        if h is not None:
            info.update(in_ch=h.in_channels, out_ch=h.out_channels, kernel="1x1",
                        stride="x".join(map(str, h.stride)), groups=1)
            return info
    # MSFD head
    if hasattr(target, "c_fuse"):
        info.update(out_ch=target.c_fuse, kernel="-", stride="-")
        return info
    if isinstance(target, nn.Upsample):
        info.update(kernel="nearest", stride=target.scale_factor)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/tables")
    ap.add_argument("--nc", type=int, default=4)
    a = ap.parse_args()
    install()
    from ultralytics.nn.tasks import DetectionModel

    out = CODE / a.out
    out.mkdir(parents=True, exist_ok=True)
    rows_all = []
    for name in ("base", "c", "cg", "m", "cc", "cm", "cgm", "ccm"):
        cfg = CODE / "cfg" / f"yolov8n-{name}.yaml"
        m = DetectionModel(str(cfg), nc=a.nc, verbose=False)
        layers = list(m.model)
        total = sum(p.numel() for p in m.parameters())
        for i, layer in enumerate(layers):
            n = sum(p.numel() for p in layer.parameters())
            t = type(layer).__name__
            if hasattr(layer, "__len__") and not hasattr(layer, "forward"):
                t = f"{type(layer[0]).__name__}x{len(layer)}"
            d = describe(layer)
            rows_all.append({"variant": name, "idx": i, "module": t, "params": n,
                             "params_pct": round(100 * n / total, 3), **d,
                             "from": str(getattr(layer, "f", ""))})
        print(f"{name:>4}: {total:,} params, {len(layers)} layers")

    path = out / "layer_config.csv"
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_all[0].keys()))
        wr.writeheader()
        wr.writerows(rows_all)
    print("wrote", path)

    # compact markdown for the CCM variant only (supplementary table)
    ccm = [r for r in rows_all if r["variant"] == "ccm"]
    lines = ["| idx | module | in | out | k | s | g | params | % |", "|---|---|---|---|---|---|---|---|---|"]
    for r in ccm:
        lines.append(f"| {r['idx']} | {r['module']} | {r['in_ch']} | {r['out_ch']} | {r['kernel']} | "
                     f"{r['stride']} | {r['groups']} | {r['params']:,} | {r['params_pct']} |")
    (out / "layer_config_ccm.md").write_text("\n".join(lines), encoding="utf-8")
    print("wrote", out / "layer_config_ccm.md")


if __name__ == "__main__":
    main()
