"""
Camera geometry shared by the memories, the metrics and the tests.

Conventions (same as omnilrs/convert_drive.py):
  * depth  = planar depth in metres (distance along the camera's +Z axis), 0 = invalid
  * pose   = T_wc, camera-to-world, OpenCV camera axes (+X right, +Y down, +Z forward)
  * pixel (i, j) has its centre at u = j + 0.5, v = i + 0.5
"""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch


def pixel_centres(H: int, W: int, device=None, dtype=torch.float32) -> Tuple[torch.Tensor, torch.Tensor]:
    v, u = torch.meshgrid(torch.arange(H, device=device, dtype=dtype) + 0.5,
                          torch.arange(W, device=device, dtype=dtype) + 0.5, indexing="ij")
    return u, v


def scale_intrinsics(K: torch.Tensor, sx: float, sy: float) -> torch.Tensor:
    """K for an image resized by (sx, sy). Works for any leading batch shape."""
    K = K.clone()
    K[..., 0, 0] *= sx
    K[..., 0, 2] *= sx
    K[..., 1, 1] *= sy
    K[..., 1, 2] *= sy
    return K


def unproject(depth: torch.Tensor, K: torch.Tensor, T_wc: torch.Tensor) -> torch.Tensor:
    """depth [B,1,H,W], K [B,3,3], T_wc [B,4,4] -> world points [B,H,W,3]."""
    B, _, H, W = depth.shape
    u, v = pixel_centres(H, W, depth.device, depth.dtype)
    z = depth[:, 0]
    x = (u[None] - K[:, 0, 2, None, None]) / K[:, 0, 0, None, None] * z
    y = (v[None] - K[:, 1, 2, None, None]) / K[:, 1, 1, None, None] * z
    pc = torch.stack([x, y, z], dim=-1)                                   # [B,H,W,3] camera frame
    return torch.einsum("bij,bhwj->bhwi", T_wc[:, :3, :3], pc) + T_wc[:, None, None, :3, 3]


def world_to_camera(pts: torch.Tensor, T_wc: torch.Tensor) -> torch.Tensor:
    """pts [N,3] (one sample), T_wc [4,4] -> camera-frame points [N,3]."""
    return (pts - T_wc[:3, 3]) @ T_wc[:3, :3]                             # R^T (p - t)


def project(pc: torch.Tensor, K: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Camera-frame points [N,3] -> u [N], v [N], z [N] (u, v undefined where z <= 0)."""
    z = pc[:, 2]
    zs = z.clamp(min=1e-6)
    return K[0, 0] * pc[:, 0] / zs + K[0, 2], K[1, 1] * pc[:, 1] / zs + K[1, 2], z


def _rotvec_to_matrix(r: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula. r [...,3] -> [...,3,3]."""
    theta = r.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    k = r / theta
    Kx = torch.zeros(r.shape[:-1] + (3, 3), dtype=r.dtype, device=r.device)
    Kx[..., 0, 1], Kx[..., 0, 2] = -k[..., 2], k[..., 1]
    Kx[..., 1, 0], Kx[..., 1, 2] = k[..., 2], -k[..., 0]
    Kx[..., 2, 0], Kx[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    eye = torch.eye(3, dtype=r.dtype, device=r.device).expand_as(Kx)
    return eye + s * Kx + (1 - c) * (Kx @ Kx)


def drift_poses(T_wc: torch.Tensor, rot_deg: float, trans_frac: float,
                generator: Optional[torch.Generator] = None) -> torch.Tensor:
    """
    Simulate odometry drift (pose-noise ablation). T_wc [B,T,4,4].
    Each frame-to-frame motion gets a small random rotation (std rot_deg per step, in degrees) and a
    translation error (std trans_frac x the distance moved in that step). Errors accumulate along the clip,
    like wheel / visual odometry. Frame 0 is kept exact.
    """
    if rot_deg <= 0 and trans_frac <= 0:
        return T_wc
    B, T = T_wc.shape[:2]
    out = [T_wc[:, 0]]
    for t in range(1, T):
        rel = torch.linalg.inv(T_wc[:, t - 1]) @ T_wc[:, t]               # true motion, in the previous camera
        noise = torch.eye(4, dtype=T_wc.dtype, device=T_wc.device).repeat(B, 1, 1)
        rv = torch.randn(B, 3, generator=generator, dtype=T_wc.dtype).to(T_wc.device) * math.radians(rot_deg)
        noise[:, :3, :3] = _rotvec_to_matrix(rv)
        step = rel[:, :3, 3].norm(dim=-1, keepdim=True)
        noise[:, :3, 3] = torch.randn(B, 3, generator=generator, dtype=T_wc.dtype).to(T_wc.device) * trans_frac * step
        out.append(out[-1] @ rel @ noise)
    return torch.stack(out, dim=1)
