"""Build a model, print parameter / FLOPs breakdown (used to calibrate the architecture)."""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(CODE / ".yolo"))
sys.path.insert(0, str(CODE / "src"))

from patch_ultralytics import install  # noqa: E402
from ultralytics.nn.tasks import DetectionModel  # noqa: E402
from ultralytics.utils.torch_utils import get_flops  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cfg", default=str(CODE / "cfg" / "yolov8n-ccm.yaml"))
    ap.add_argument("--nc", type=int, default=80)
    ap.add_argument("--img", type=int, default=640)
    ap.add_argument("--rows", action="store_true", help="print per-layer parameters")
    a = ap.parse_args()

    install()
    m = DetectionModel(a.cfg, nc=a.nc, verbose=False)
    total = sum(p.numel() for p in m.parameters())
    gf = get_flops(m, a.img)
    print(f"cfg            : {a.cfg}")
    print(f"parameters     : {total/1e6:.3f} M")
    print(f"GFLOPs @{a.img}  : {gf:.2f}")
    print(f"layers         : {len(m.model)}")

    if a.rows:
        print(f"\n{'idx':>3} {'from':>10} {'n':>3} {'params':>10}  {'module':<40} args")
        tot = 0
        for i, layer in enumerate(m.model):
            n = sum(p.numel() for p in layer.parameters())
            tot += n
            t = type(layer).__name__ if not hasattr(layer, "__len__") else type(layer[0]).__name__ + f"x{len(layer)}"
            f = getattr(layer, "f", None)
            print(f"{i:>3} {str(f):>10} {1:>3} {n:>10}  {t:<40}")
        print(f"{'':>3} {'':>10} {'':>3} {tot:>10}  TOTAL")


if __name__ == "__main__":
    main()
