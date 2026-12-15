"""Train one YOLO-CCM variant (or a baseline) with a fixed protocol.

Supports resuming: if `runs/<name>/weights/last.pt` exists, `--resume` continues from
the last saved epoch instead of restarting.

  python src/train.py --cfg cfg/yolov8n-ccm.yaml --data data/grddc2020/grddc2020.yaml --seed 0 --name ccm_grddc_s0
  python src/train.py --name ccm_grddc_s0 --resume
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_CONFIG_DIR", str(CODE / ".yolo"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_DISABLED"] = "true"
os.environ["COMET_MODE"] = "DISABLED"
sys.modules["wandb"] = None  # block wandb: it cannot handle non-ASCII run paths
if __name__ != "__main__":  # dataloader worker: never touch the GPU (WDDM context pressure)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(CODE / "src"))

import torch  # noqa: E402

try:  # tiny Windows pagefile: avoid /dev/shm style segments for worker tensors
    torch.multiprocessing.set_sharing_strategy("file_system")
except Exception:
    pass

from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.callbacks import default_callbacks  # noqa: E402

for _k in list(default_callbacks):
    if _k.split("_")[0] in {"wandb", "comet", "clearml", "neptune", "dvc", "mlflow", "ray", "tensorboard"}:
        default_callbacks.pop(_k, None)

import ultralytics.data.build as _build  # noqa: E402

try:  # WDDM: pinned memory + extra worker contexts make CUDA allocations fail
    _build.PIN_MEMORY = False
    _orig_init = _build.InfiniteDataLoader.__init__

    def _init_no_pin(self, *args, **kwargs):
        kwargs["pin_memory"] = False
        _orig_init(self, *args, **kwargs)

    _build.InfiniteDataLoader.__init__ = _init_no_pin
except Exception:
    pass

from patch_ultralytics import install  # noqa: E402


def transfer_weights(model, weights: Path) -> None:
    ck = torch.load(weights, map_location="cpu", weights_only=False)
    sd = (ck.get("model") or ck).float().state_dict() if hasattr(ck, "get") else ck
    tgt = model.state_dict()
    matched = {k: v for k, v in sd.items() if k in tgt and tgt[k].shape == v.shape}
    tgt.update(matched)
    model.load_state_dict(tgt)
    print(f"[transfer] {len(matched)}/{len(tgt)} tensors initialised from {weights.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=False)
    g.add_argument("--cfg")
    g.add_argument("--weights")
    g.add_argument("--resume", action="store_true", help="resume from runs/<name>/weights/last.pt")
    ap.add_argument("--data", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", default="none")
    ap.add_argument("--pretrained", default=str(CODE / "yolov8n.pt"))
    a = ap.parse_args()

    install()
    runs = CODE / "runs"
    runs.mkdir(exist_ok=True)
    run_dir = runs / a.name
    last = run_dir / "weights" / "last.pt"

    t0 = time.time()
    if a.resume:
        if not last.exists():
            raise SystemExit(f"no checkpoint to resume: {last}")
        print(f"[resume] {last}")
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        if not (a.cfg or a.weights):
            raise SystemExit("one of --cfg / --weights / --resume is required")
        if a.cfg:
            model = YOLO(a.cfg, task="detect")
            pre = Path(a.pretrained)
            if pre.exists():
                transfer_weights(model.model, pre)
        else:
            model = YOLO(a.weights)
        model.train(
            data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
            workers=a.workers, cache=a.cache, optimizer="SGD", lr0=0.01, lrf=0.01,
            momentum=0.937, weight_decay=0.0005, warmup_epochs=3.0, cos_lr=False,
            patience=0, seed=a.seed, deterministic=True, amp=True, plots=True, val=True,
            save=True, project=str(runs), name=a.name, exist_ok=True, verbose=True,
        )
    dt = time.time() - t0

    data = a.data
    if not data:  # resumed run: take the dataset from the checkpoint args
        ck = torch.load(last, map_location="cpu", weights_only=False)
        data = (ck.get("train_args") or {}).get("data")
    imgsz = a.imgsz

    def metric_dict(met):
        return {
            "mAP50": float(met.box.map50),
            "mAP50_95": float(met.box.map),
            "precision": float(met.box.mp),
            "recall": float(met.box.mr),
            "per_class_map50": [float(x) for x in met.box.ap50],
            "per_class_map": [float(x) for x in met.box.ap],
            "per_class_p": [float(x) for x in met.box.p],
            "per_class_r": [float(x) for x in met.box.r],
            "names": list(met.names.values()) if hasattr(met, "names") else [],
        }

    try:
        metrics = model.val(data=data, split="test", imgsz=imgsz, device=a.device, plots=True)
        res = {"split": "test"}
    except Exception as exc:
        print("[warn] test split evaluation failed:", exc)
        metrics = model.val(data=data, imgsz=imgsz, device=a.device, plots=True)
        res = {"split": "val"}
    res.update({
        "name": a.name,
        "cfg": a.cfg,
        "weights": a.weights,
        "data": data,
        "seed": a.seed,
        "epochs": a.epochs,
        "train_seconds": round(dt, 1),
        "metrics": metric_dict(metrics),
    })
    out = run_dir / "result.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res["metrics"], indent=2))


if __name__ == "__main__":
    main()
