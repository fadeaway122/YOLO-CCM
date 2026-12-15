"""YOLO-CCM modules: EMSC / C2f_EMSC / CGBlock / MSFD.

Reimplementation following the manuscript (paper-sr3):
  Eq.(1)-(5)   EMSC   : 1x1 -> channel split (ratio 0.5) -> 4 parallel branches k={1,3,5,7}
                        -> concat -> 1x1 (BN + SiLU)
  Eq.(6)-(7)   CGBlock: 1x1 proj -> [3x3 conv (f_loc) ; 3x3 dilated conv (f_sur)] -> concat
                        -> 1x1 joint -> BN + PReLU -> channel attention (GAP-FC/r-PReLU-FC-sigmoid)
                        -> * weights -> + h(X)  [h: 1x1 conv + BN, residual alignment]
  Eq.(8)-(11)  MSFD   : cross-scale fusion (up / down) -> 1x1 -> split -> depthwise-separable
                        fuse (residual) -> decoupled cls/reg branches, ONE CBS each.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules import Conv, Detect

__all__ = ["EMSC", "C2f_EMSC", "CGBlock", "MSFDHead"]


class EMSC(nn.Module):
    """Efficient Multi-Scale Convolution (Fig. 2a, Eq. 1-5)."""

    def __init__(self, c1: int, c2: int | None = None, ratio: float = 0.5, split: float = 0.25):
        super().__init__()
        c2 = c1 if c2 is None else c2
        self.cv1 = Conv(c1, c2, 1, 1)  # Eq.(1)
        self.c_cheap = int(round(c2 * ratio))  # x_cheap channels (Eq. 2)
        self.c_group = c2 - self.c_cheap  # x_group channels (Eq. 2)
        n_branch = int(round(1 / split))  # 4
        self.c_branch = max(1, self.c_group // n_branch)
        self.branches = nn.ModuleList(
            Conv(self.c_group, self.c_branch, k, 1, p=k // 2) for k in (1, 3, 5, 7)
        )
        c_cat = self.c_cheap + n_branch * self.c_branch  # Eq.(4)
        self.cv2 = Conv(c_cat, c2, 1, 1)  # Eq.(5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv1(x)
        feats = [b(y[:, self.c_cheap:]) for b in self.branches]
        if self.c_cheap:
            feats.insert(0, y[:, : self.c_cheap])
        return self.cv2(torch.cat(feats, dim=1))


class C2f_EMSC(nn.Module):
    """C2f structure with the bottleneck replaced by EMSC (Fig. 2b)."""

    def __init__(self, c1: int, c2: int, n: int = 1, shortcut: bool = False, g: int = 1, e: float = 0.5):
        super().__init__()
        self.c = int(c2 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)
        self.m = nn.ModuleList(EMSC(self.c, self.c) for _ in range(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class CGBlock(nn.Module):
    """Context-guided downsampling block (Fig. 3, Eq. 6-7).

    The block runs at a bottleneck width (c2/4) so that replacing a stride-2 Conv
    with context modelling does not inflate the parameter count.
    """

    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 2, r: int = 16):
        super().__init__()
        c_mid = max(16, c2 // 4)
        self.proj = Conv(c1, c_mid, 1, 1)
        self.f_loc = Conv(c_mid, c_mid, k, s, p=k // 2)  # local 3x3 feature extractor
        self.f_sur = Conv(c_mid, c_mid, k, s, p=2, d=2)  # dilated 3x3 context extractor
        self.joint = Conv(2 * c_mid, c2, 1, 1)  # f_joi: concat + 1x1, restores c2
        self.act = nn.PReLU(c2)
        hidden = max(8, c2 // r)
        self.f_glo = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(c2, hidden, 1, 1),
            nn.PReLU(hidden),
            nn.Conv2d(hidden, c2, 1, 1),
            nn.Sigmoid(),
        )
        self.h = nn.Sequential(  # residual dimension alignment h(X)
            nn.Conv2d(c1, c2, 1, s, 0, bias=False),
            nn.BatchNorm2d(c2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.proj(x)
        loc = self.f_loc(y)
        sur = self.f_sur(y)
        j = self.act(self.joint(torch.cat([loc, sur], dim=1)))
        return j * self.f_glo(j) + self.h(x)


class MSFDHead(Detect):
    """Multi-Scale Fusion Detection head (Fig. 4, Eq. 8-11)."""

    def __init__(self, nc: int = 80, ch: tuple = ()):
        super().__init__(nc, ch)
        c = max(16, ch[0] // 4, self.reg_max * 4)  # 64 for n-scale
        self.c_fuse = c
        self.align = nn.ModuleList(Conv(ci, c, 1) for ci in ch)
        # "Down(.)" implemented as strided depthwise conv + 1x1
        self.down = nn.ModuleList(
            [nn.Sequential(
                nn.Conv2d(c, c, 3, 2, 1, groups=c, bias=False),
                nn.Conv2d(c, c, 1, 1, 0, bias=False),
                nn.BatchNorm2d(c),
                nn.SiLU(inplace=True),
            ) for _ in range(2)]
        )
        self.fuse = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(n_in * c, c, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(c),
                    nn.SiLU(inplace=True),
                )
                for n_in in (2, 3, 2)
            ]
        )
        # split -> depthwise separable fusion (Eq. 9-10), residual form
        self.split_conv = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(c // 2, c // 2, 3, 1, 1, groups=c // 2, bias=False),
                    nn.Conv2d(c // 2, c // 2, 1, 1, 0, bias=False),
                    nn.BatchNorm2d(c // 2),
                    nn.SiLU(inplace=True),
                )
                for _ in range(3)
            ]
        )
        # decoupled branches: ONE CBS each (instead of the original two)
        self.cv2 = nn.ModuleList(
            nn.Sequential(Conv(c, c, 3), nn.Conv2d(c, 4 * self.reg_max, 1)) for _ in range(3)
        )
        self.cv3 = nn.ModuleList(
            nn.Sequential(Conv(c, c, 3), nn.Conv2d(c, self.nc, 1)) for _ in range(3)
        )

    # ---- cross-scale fusion (Eq. 8) ----
    def fuse_features(self, x):
        a = [self.align[i](xi) for i, xi in enumerate(x)]
        out = []
        for i in range(self.nl):
            parts = [a[i]]
            if i > 0:  # neighbour i-1 is finer -> downsample it to this level
                parts.insert(0, self.down[i - 1](a[i - 1]))
            if i < self.nl - 1:  # neighbour i+1 is coarser -> upsample it to this level
                parts.append(F.interpolate(a[i + 1], size=a[i].shape[-2:], mode="nearest"))
            f = self.fuse[i](torch.cat(parts, dim=1))
            za, zb = f.chunk(2, dim=1)  # Eq.(9)
            out.append(torch.cat([self.split_conv[i](za), zb], dim=1))  # Eq.(10)
        return out

    def forward(self, x):
        # Fuse across scales first, then let the parent Detect class run the
        # decoupled branches and the box decoding. Delegating keeps this head
        # working across Ultralytics releases: 8.1.x decodes inline, 8.3+ via
        # Detect._inference, and hand-rolling either would break the other.
        return super().forward(self.fuse_features(x))

    def bias_init(self):
        for a, b, s in zip(self.cv2, self.cv3, self.stride):
            a[-1].bias.data[:] = 1.0
            b[-1].bias.data[: self.nc] = torch.log(torch.tensor(5 / self.nc / (640 / s) ** 2))
