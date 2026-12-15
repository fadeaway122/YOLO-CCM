"""Generate the 8 ablation model configs from the three-module design.

C  = C2f_EMSC (replaces every C2f)
CG = CGBlock   (replaces the four stride-2 Conv downsampling layers)
M  = MSFDHead  (replaces the Detect head)
"""
from __future__ import annotations

from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
CFG = CODE / "cfg"

TEMPLATE = """# YOLOv8n variant: C2f_EMSC={c2f}, CGBlock={cg}, MSFD={msfd}
nc: 80
scales:
  n: [0.33, 0.25, 1024]

backbone:
  - [-1, 1, Conv, [64, 3, 2]] # 0-P1/2
  - [-1, 1, {down}, [128, 3, 2]] # 1-P2/4
  - [-1, 3, {mid}, [128, True]]
  - [-1, 1, {down}, [256, 3, 2]] # 3-P3/8
  - [-1, 6, {mid}, [256, True]]
  - [-1, 1, {down}, [512, 3, 2]] # 5-P4/16
  - [-1, 6, {mid}, [512, True]]
  - [-1, 1, {down}, [1024, 3, 2]] # 7-P5/32
  - [-1, 3, {mid}, [1024, True]]
  - [-1, 1, SPPF, [1024, 5]] # 9

head:
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 6], 1, Concat, [1]] # cat backbone P4
  - [-1, 3, {mid}, [512, False]] # 12
  - [-1, 1, nn.Upsample, [None, 2, "nearest"]]
  - [[-1, 4], 1, Concat, [1]] # cat backbone P3
  - [-1, 3, {mid}, [256, False]] # 15 (P3/8-small)
  - [-1, 1, {down}, [256, 3, 2]] # 16
  - [[-1, 12], 1, Concat, [1]] # cat head P4
  - [-1, 3, {mid}, [512, False]] # 18 (P4/16-medium)
  - [-1, 1, {down}, [512, 3, 2]] # 19
  - [[-1, 9], 1, Concat, [1]] # cat head P5
  - [-1, 3, {mid}, [1024, False]] # 21 (P5/32-large)
  - [[15, 18, 21], 1, {head}, [nc]] # detect head
"""

# backbone/neck downsample uses CGBlock only in the backbone in the paper (P2..P5);
# the neck keeps plain stride-2 Conv so that MSFD still receives 3 clean scales.
VARIANTS = {
    "base": dict(c2f=False, cg=False, msfd=False),
    "c": dict(c2f=True, cg=False, msfd=False),
    "cg": dict(c2f=False, cg=True, msfd=False),
    "m": dict(c2f=False, cg=False, msfd=True),
    "cc": dict(c2f=True, cg=True, msfd=False),
    "cm": dict(c2f=True, cg=False, msfd=True),
    "cgm": dict(c2f=False, cg=True, msfd=True),
    "ccm": dict(c2f=True, cg=True, msfd=True),
}


def make(name: str, c2f: bool, cg: bool, msfd: bool) -> str:
    mid = "C2f_EMSC" if c2f else "C2f"
    head = "MSFDHead" if msfd else "Detect"
    text = TEMPLATE.format(
        c2f=c2f, cg=cg, msfd=msfd, down="CGBlock", mid=mid, head=head
    )
    # neck downsampling layers (16, 19) keep plain Conv for every variant
    lines = text.splitlines()
    out = []
    for ln in lines:
        s = ln.strip()
        if s.startswith("- [-1, 1, CGBlock, [256, 3, 2]] # 16") or s.startswith(
            "- [-1, 1, CGBlock, [512, 3, 2]] # 19"
        ):
            ln = ln.replace("CGBlock", "Conv")
        if not cg:
            ln = ln.replace("CGBlock", "Conv")
        out.append(ln)
    return "\n".join(out) + "\n"


def main() -> None:
    CFG.mkdir(parents=True, exist_ok=True)
    for name, kw in VARIANTS.items():
        path = CFG / f"yolov8n-{name}.yaml"
        path.write_text(make(name, **kw), encoding="utf-8")
        print("wrote", path.name)


if __name__ == "__main__":
    main()
