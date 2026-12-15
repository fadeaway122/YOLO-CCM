"""Register YOLO-CCM modules into Ultralytics' model parser.

`parse_model` resolves module names from `ultralytics.nn.tasks.__dict__` and branches on
explicit class sets.  We therefore (1) inject the custom classes into that namespace and
(2) rebuild `parse_model` from its own source with the two class sets extended, so the
custom modules get the same channel/width/n handling as the built-in ones.
"""
from __future__ import annotations

import inspect

import ultralytics.nn.tasks as T

from ccm_modules import C2f_EMSC, CGBlock, MSFDHead

_PATCH_MARK = "_ccm_parse_model_installed"


def _rebuild_parse_model():
    src = inspect.getsource(T.parse_model)

    old_a = "        if m in {\n            Classify,"
    new_a = "        if m in {\n            C2f_EMSC,\n            CGBlock,\n            Classify,"
    if src.count(old_a) != 1:
        raise RuntimeError("parse_model source changed: cannot patch module set")

    old_b = "        elif m in {Detect, WorldDetect, Segment, Pose, OBB, ImagePoolingAttn, v10Detect}:"
    new_b = "        elif m in {Detect, MSFDHead, WorldDetect, Segment, Pose, OBB, ImagePoolingAttn, v10Detect}:"
    if src.count(old_b) != 1:
        raise RuntimeError("parse_model source changed: cannot patch detect set")

    src = src.replace(old_a, new_a).replace(old_b, new_b)
    ns = T.__dict__
    exec(compile(src, "<ccm_parse_model>", "exec"), ns)
    return ns["parse_model"]


def install() -> None:
    """Idempotent installation of the YOLO-CCM modules."""
    T.C2f_EMSC = C2f_EMSC
    T.CGBlock = CGBlock
    T.MSFDHead = MSFDHead
    if getattr(T, _PATCH_MARK, False):
        return
    T.parse_model = _rebuild_parse_model()
    setattr(T, _PATCH_MARK, True)


def model_params(model) -> tuple[int, float]:
    """(parameters, GFLOPs @640) for a built DetectionModel."""
    from ultralytics.utils.torch_utils import get_flops

    n = sum(p.numel() for p in model.parameters())
    return n, get_flops(model, 640)
