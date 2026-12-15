"""Efficiency benchmark: parameters, GFLOPs, latency/FPS (GPU + CPU), model size, per-layer params."""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(CODE / ".yolo"))
sys.path.insert(0, str(CODE / "src"))

import torch  # noqa: E402

from patch_ultralytics import install  # noqa: E402


def warm_time(model, x, device, iters=50, warmup=10):
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model(x)
            if device == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000)
    return statistics.median(ts), statistics.mean(ts), statistics.pstdev(ts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    install()
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    m = YOLO(a.weights).model.float()
    n_par = sum(p.numel() for p in m.parameters())
    gf = get_flops(m, a.imgsz)

    res = {
        "weights": str(a.weights),
        "params_M": round(n_par / 1e6, 4),
        "gflops": round(gf, 3),
        "size_MB": round(Path(a.weights).stat().st_size / 1e6, 2),
        "imgsz": a.imgsz,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else platform.processor(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }

    for dev in ["cuda", "cpu"]:
        if dev == "cuda" and not torch.cuda.is_available():
            continue
        mm = m.to(dev)
        x = torch.zeros(1, 3, a.imgsz, a.imgsz, device=dev)
        med, mean, std = warm_time(mm, x, dev, iters=a.iters if dev == "cuda" else max(10, a.iters // 5))
        res[f"{dev}_median_ms"] = round(med, 2)
        res[f"{dev}_mean_ms"] = round(mean, 2)
        res[f"{dev}_std_ms"] = round(std, 2)
        res[f"{dev}_fps"] = round(1000 / med, 1)

    # theoretical MACs from conv/linear layers (sanity check vs thop)
    layers = []
    for i, layer in enumerate(m.model):
        layers.append(
            {
                "idx": i,
                "type": type(layer).__name__ if not hasattr(layer, "__len__") else f"{type(layer[0]).__name__}x{len(layer)}",
                "params": sum(p.numel() for p in layer.parameters()),
            }
        )
    res["per_layer_params"] = layers
    out = Path(a.out) if a.out else CODE / "results" / "efficiency" / (Path(a.weights).stem + ".json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "per_layer_params"}, indent=2))


if __name__ == "__main__":
    main()
