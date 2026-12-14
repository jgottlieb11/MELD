"""
Pose-warp baseline: memory without any learning.

Lit, confident depth predictions of a no-memory model are kept as 3D points (same store, same write rule
as memory G). In a later frame the points are rendered into the camera, and wherever the current pixel
is dark and a remembered point lands on it, the remembered depth replaces the prediction.

If MELD-G is not better than this, the learned parts of G add nothing.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .geometry import scale_intrinsics, unproject
from .memory import PointStore, luminance, render_points


class PoseWarp:
    def __init__(self, voxel: float = 0.05, decay: float = 0.95, drop: float = 0.1, cap: int = 200_000,
                 write_stride: int = 4, lit_thresh: float = 0.05, sat_thresh: float = 0.98, conf_thresh: float = 0.5,
                 render_div: int = 4):
        self.voxel, self.decay, self.drop, self.cap = voxel, decay, drop, cap
        self.stride, self.lit, self.sat, self.gamma, self.div = write_stride, lit_thresh, sat_thresh, conf_thresh, render_div
        self.state = None

    def reset(self):
        self.state = None

    @torch.no_grad()
    def __call__(self, image, K, T_wc, depth, conf, write_depth=None):
        """One frame, one sample: image [1,3,H,W], K [1,3,3], T_wc [1,4,4], depth/conf [1,1,H,W] -> depth [1,1,H,W].
        write_depth: diagnostic only. Store this (TRUE) depth with full trust instead of the prediction."""
        H, W = depth.shape[-2:]
        out = depth
        lum = luminance(image)
        if self.state is not None and self.state["xyz"].shape[0] > 0:
            Hr, Wr = H // self.div, W // self.div
            K_r = scale_intrinsics(K, Wr / W, Hr / H)[0]
            d, m, _, _ = render_points(self.state["xyz"], self.state["feat"], self.state["conf"], K_r, T_wc[0], Hr, Wr)
            d = F.interpolate(d[None], size=(H, W), mode="nearest")
            m = F.interpolate(m[None], size=(H, W), mode="nearest") > 0
            out = torch.where(m & (lum <= self.lit), d, depth)
        s = self.stride
        if write_depth is not None:
            depth, conf = write_depth, (write_depth > 0).to(depth.dtype)
        pts = unproject(depth, K, T_wc)[0, s // 2::s, s // 2::s]
        dz, cf = depth[0, 0, s // 2::s, s // 2::s], conf[0, 0, s // 2::s, s // 2::s]
        l = F.avg_pool2d(lum, s)[0, 0]
        ok = (l > self.lit) & (l < self.sat) & (cf > self.gamma) & (dz > 0)
        st = self.state if self.state is not None else PointStore.empty(1, depth.device, depth.dtype)
        self.state = PointStore.add(st, pts[ok], depth.new_zeros(int(ok.sum()), 1), cf[ok], self.voxel, self.decay,
                                    self.drop, self.cap)
        return out
