"""
Depth heads. V-JEPA 2.1 ships no depth head, so the head is ours and is trained from scratch.

DPTHead    : the dense-prediction head of Ranftl et al. (ICCV 2021, "Vision Transformers for Dense
             Prediction"), in the form used by Depth Anything V2. Four token levels are turned into a
             feature pyramid (1/4, 1/8, 1/16, 1/32 of the image), fused coarse-to-fine, and upsampled to
             a full-resolution map.
LinearHead : one linear layer on the frozen tokens (the linear-probe protocol), as the weakest baseline.

Both return two maps at image resolution:
    log-depth  (natural log of the depth in the canonical camera, bounded to [log d_min, log d_max])
    confidence logit (trained to say whether the depth of that pixel is within 25 % of the truth)

Memory enters the DPT head as `delta` [B, mem_dim, h, w]: it is added to every pyramid level through a
1x1 convolution that starts at zero, so a head with memory starts exactly equal to the head without.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConvUnit(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(ch, ch, 3, 1, 1)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(F.relu(x))))


class FeatureFusionBlock(nn.Module):
    def __init__(self, ch: int, has_skip: bool = True):
        super().__init__()
        self.rcu_skip = ResidualConvUnit(ch) if has_skip else None        # the coarsest level has no skip input
        self.rcu_out = ResidualConvUnit(ch)
        self.out_conv = nn.Conv2d(ch, ch, 1)

    def forward(self, x, skip=None, size=None):
        if skip is not None:
            x = x + self.rcu_skip(skip)
        x = self.rcu_out(x)
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=True) if size is not None else \
            F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=True)
        return self.out_conv(x)


class _Bounded(nn.Module):
    """Raw map -> log-depth inside [log d_min, log d_max]. A raw value of 0 gives the geometric mean."""

    def __init__(self, d_min: float, d_max: float):
        super().__init__()
        self.lo, self.span = math.log(d_min), math.log(d_max) - math.log(d_min)

    def forward(self, raw):
        return self.lo + torch.sigmoid(raw) * self.span


class DPTHead(nn.Module):
    def __init__(self, in_dim: int = 1024, features: int = 128, out_channels: Sequence[int] = (128, 256, 512, 512),
                 mem_dim: int = 0, d_min: float = 0.05, d_max: float = 200.0):
        super().__init__()
        oc = list(out_channels)
        self.projects = nn.ModuleList(nn.Conv2d(in_dim, c, 1) for c in oc)
        self.resize = nn.ModuleList([
            nn.ConvTranspose2d(oc[0], oc[0], 4, 4),                        # x4  -> 1/4 of the image
            nn.ConvTranspose2d(oc[1], oc[1], 2, 2),                        # x2  -> 1/8
            nn.Identity(),                                                 #        1/16
            nn.Conv2d(oc[3], oc[3], 3, 2, 1),                              # /2  -> 1/32
        ])
        self.layer_rn = nn.ModuleList(nn.Conv2d(c, features, 3, 1, 1, bias=False) for c in oc)
        self.refine = nn.ModuleList(FeatureFusionBlock(features, has_skip=i < 3) for i in range(4))
        self.mem_dim = mem_dim
        if mem_dim > 0:
            self.inject = nn.ModuleList(nn.Conv2d(mem_dim, features, 1) for _ in range(4))
            for m in self.inject:
                nn.init.zeros_(m.weight)
                nn.init.zeros_(m.bias)
        self.out1 = nn.Conv2d(features, features // 2, 3, 1, 1)
        self.out2 = nn.Sequential(nn.Conv2d(features // 2, 32, 3, 1, 1), nn.ReLU(), nn.Conv2d(32, 2, 1))
        self.bound = _Bounded(d_min, d_max)

    def forward(self, levels: List[torch.Tensor], hw: Tuple[int, int], out_hw: Tuple[int, int],
                delta: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        h, w = hw
        feats = []
        for i, tok in enumerate(levels):
            x = tok.transpose(1, 2).reshape(tok.shape[0], -1, h, w)
            x = self.layer_rn[i](self.resize[i](self.projects[i](x)))
            if delta is not None and self.mem_dim > 0:
                x = x + self.inject[i](F.interpolate(delta, size=x.shape[-2:], mode="bilinear", align_corners=False))
            feats.append(x)
        p = self.refine[3](feats[3], size=feats[2].shape[-2:])
        p = self.refine[2](p, feats[2], size=feats[1].shape[-2:])
        p = self.refine[1](p, feats[1], size=feats[0].shape[-2:])
        p = self.refine[0](p, feats[0])
        out = self.out2(F.interpolate(self.out1(p), size=out_hw, mode="bilinear", align_corners=True))
        return self.bound(out[:, :1]), out[:, 1:]


class LinearHead(nn.Module):
    """Linear probe: one 1x1 convolution on the four token levels, then bilinear upsampling. No memory."""

    def __init__(self, in_dim: int = 1024, d_min: float = 0.05, d_max: float = 200.0, **_):
        super().__init__()
        self.linear = nn.Conv2d(4 * in_dim, 2, 1)
        self.bound = _Bounded(d_min, d_max)
        self.mem_dim = 0

    def forward(self, levels, hw, out_hw, delta=None):
        h, w = hw
        x = torch.cat([t.transpose(1, 2).reshape(t.shape[0], -1, h, w) for t in levels], dim=1)
        out = F.interpolate(self.linear(x), size=out_hw, mode="bilinear", align_corners=False)
        return self.bound(out[:, :1]), out[:, 1:]
