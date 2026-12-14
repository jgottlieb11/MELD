"""
Evaluation metrics, reported separately for lit pixels, shadow pixels, and the two kinds of shadow pixel
that matter for a memory model:

    shadow_seen   in shadow now, but the same surface point was visible AND lit in an earlier frame
    shadow_never  in shadow now and never seen lit before (memory cannot help here; a model that improves
                  on these pixels is not doing it through memory)

"Seen lit before" is decided from the labels only (true depth, true poses, shadow masks), so it is the
same for every model that is evaluated.

AbsRel, RMSE and delta1 follow Eigen et al. (2014); SILog x100 is the KITTI benchmark form.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from .geometry import project, unproject, world_to_camera

BUCKETS = ("all", "lit", "shadow", "shadow_seen", "shadow_never")


def depth_errors(pred: torch.Tensor, gt: torch.Tensor, mask: torch.Tensor) -> Optional[Dict[str, float]]:
    """pred, gt in metres, any shape; mask selects the pixels. None if fewer than 50 pixels."""
    m = mask & (gt > 0)
    n = int(m.sum())
    if n < 50:
        return None
    p, g = pred[m].double().clamp(min=1e-3), gt[m].double()
    d = torch.log(p) - torch.log(g)
    return dict(absrel=float(((p - g).abs() / g).mean()), rmse=float(torch.sqrt(((p - g) ** 2).mean())),
                d1=float((torch.maximum(p / g, g / p) < 1.25).double().mean()),
                silog=float(100.0 * torch.sqrt(((d ** 2).mean() - d.mean() ** 2).clamp(min=0))), n=n)


class SeenTracker:
    """Feed the frames of one sequence in order; `update` says which pixels were seen lit before."""

    def __init__(self, tol: float = 0.03, abs_tol: float = 0.02, prev_stride: int = 1, max_prev: int = 0,
                 lit_margin: int = 2):
        """lit_margin: an earlier pixel counts as lit only if every pixel within this distance is lit too
        (pixels on a shadow edge are neither clearly lit nor clearly dark)."""
        self.tol, self.abs_tol, self.prev_stride, self.max_prev = tol, abs_tol, prev_stride, max_prev
        self.lit_margin = lit_margin
        self.frames: List[tuple] = []

    @torch.no_grad()
    def update(self, depth: torch.Tensor, shadow: torch.Tensor, K: torch.Tensor, T_wc: torch.Tensor) -> torch.Tensor:
        """depth [1,H,W] m, shadow [1,H,W] bool, K [3,3], T_wc [4,4] -> seen_lit_before [1,H,W] bool."""
        H, W = depth.shape[-2:]
        seen = torch.zeros_like(shadow)
        query = shadow & (depth > 0)                                       # only shadow pixels need the answer
        if query.any() and self.frames:
            pts = unproject(depth[None], K[None], T_wc[None])[0][query[0]]                  # [P,3]
            hit = torch.zeros(pts.shape[0], dtype=torch.bool, device=depth.device)
            prev = self.frames[:: self.prev_stride]
            if self.max_prev:
                prev = prev[-self.max_prev:]
            for d_s, lit_s, K_s, T_s in prev:
                u, v, z = project(world_to_camera(pts, T_s), K_s)
                inside = (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
                iu, iv = u.floor().long().clamp(0, W - 1), v.floor().long().clamp(0, H - 1)
                ds = d_s[0, iv, iu]
                vis = inside & (ds > 0) & ((z - ds).abs() < self.tol * ds + self.abs_tol)
                hit |= vis & lit_s[0, iv, iu]
            seen[0][query[0]] = hit
        lit = (~shadow & (depth > 0)).float()
        if self.lit_margin > 0:
            k = 2 * self.lit_margin + 1
            lit = -F.max_pool2d(-lit[None], k, 1, self.lit_margin)[0]      # erosion
        self.frames.append((depth, lit > 0.5, K, T_wc))
        return seen


def align_affine(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Per-image least-squares scale and shift (s * pred + b) fitted on all labelled pixels, as in the LuMon
    benchmark. Used to score models that do not predict metric depth; apply it to EVERY model in that table."""
    m = gt > 0
    p, g = pred[m].double(), gt[m].double()
    A = torch.stack([p, torch.ones_like(p)], dim=1)
    s, b = torch.linalg.lstsq(A, g[:, None]).solution[:, 0]
    return (pred.double() * s + b).clamp(min=1e-3).to(pred.dtype)


class MetricLog:
    """Per-image errors per bucket; the reported number is the mean over images (the usual protocol)."""

    def __init__(self, align: bool = False):
        self.align = align
        self.rows: Dict[str, List[Dict[str, float]]] = {b: [] for b in BUCKETS}

    def add(self, pred, gt, shadow, seen):
        valid = gt > 0
        if self.align and int(valid.sum()) >= 50:
            pred = align_affine(pred, gt)
        masks = dict(all=valid, lit=valid & ~shadow, shadow=valid & shadow, shadow_seen=valid & shadow & seen,
                     shadow_never=valid & shadow & ~seen)
        for b, m in masks.items():
            e = depth_errors(pred, gt, m)
            if e is not None:
                self.rows[b].append(e)

    def summary(self) -> Dict[str, Dict[str, float]]:
        out = {}
        for b, rows in self.rows.items():
            if rows:
                out[b] = {k: sum(r[k] for r in rows) / len(rows) for k in ("absrel", "rmse", "d1", "silog")}
                out[b]["images"] = len(rows)
                out[b]["pixels"] = int(sum(r["n"] for r in rows))
        return out


# ---------------------------------------------------------------------------------- synthetic shadow test
"""
Synthetic shadow ("relight") test. The real test sets have no lighting change, so memory has nothing to
recall there. Here the LAST frame of each clip gets an artificial cast shadow (a smooth random blob mask,
hard edge, ~40% of the image) darkened by a fixed gain, while the earlier frames stay as rendered. The true
depth does not change, so the error can be followed as the shadow gets deeper.

Scored pixels ("synth") are inside the mask AND lit in the original render AND labelled. They split into
synth_seen (the same surface point was lit in an earlier frame of the history) and synth_never.
"outside" = labelled pixels outside the mask (should not change with the gain). All numbers are labelled
SYNTHETIC SHADOW; they are not the real-shadow results.
"""
RELIGHT_BUCKETS = ("synth", "synth_seen", "synth_never", "outside")


def synthetic_shadow_mask(H: int, W: int, seed: int, cover: float = 0.4, cells: int = 6) -> torch.Tensor:
    """Deterministic blob mask [1,H,W] bool covering `cover` of the image. Same for every model."""
    g = torch.Generator().manual_seed(int(seed))
    z = F.interpolate(torch.randn(1, 1, cells, cells, generator=g), size=(H, W), mode="bicubic", align_corners=False)[0]
    return z > torch.quantile(z.flatten(), 1.0 - cover)


def darken(image: torch.Tensor, mask: torch.Tensor, gain: float) -> torch.Tensor:
    """image [3,H,W] in [0,1]; pixels in mask are multiplied by gain and re-quantised to 8 bit (as a camera would)."""
    dark = torch.round(image * gain * 255.0) / 255.0
    return torch.where(mask, dark, image)


class RelightLog:
    def __init__(self, align: bool = False):
        self.align = align
        self.rows: Dict[str, List[Dict[str, float]]] = {b: [] for b in RELIGHT_BUCKETS}
        self.dark: List[float] = []

    def add(self, pred, gt, mask, scored, seen, lum, lit_thresh: float = 0.05):
        """pred/gt [1,H,W] m; mask: synthetic shadow; scored: mask & originally lit & labelled; lum: darkened luminance."""
        valid = gt > 0
        if self.align and int(valid.sum()) >= 50:
            pred = align_affine(pred, gt)
        masks = dict(synth=scored, synth_seen=scored & seen, synth_never=scored & ~seen, outside=valid & ~mask)
        for b, m in masks.items():
            e = depth_errors(pred, gt, m)
            if e is not None:
                self.rows[b].append(e)
        if int(scored.sum()) > 0:
            self.dark.append(float((lum[scored] <= lit_thresh).float().mean()))

    def summary(self) -> Dict[str, Dict[str, float]]:
        out = {}
        for b, rows in self.rows.items():
            if rows:
                out[b] = {k: sum(r[k] for r in rows) / len(rows) for k in ("absrel", "rmse", "d1", "silog")}
                out[b]["images"] = len(rows)
                out[b]["pixels"] = int(sum(r["n"] for r in rows))
        out["dark_frac"] = sum(self.dark) / max(len(self.dark), 1)      # share of scored pixels below the memory's lit threshold
        return out
