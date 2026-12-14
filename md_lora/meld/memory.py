"""
The four MELD memories. They share one interface so they can be compared fairly:

    state = mem.init_state(batch_size)
    delta, aux = mem.read(state, x, frame)          # before the depth head: what does memory say now?
    log_depth  = mem.fuse_depth(log_depth, conf_logit, aux, frame)   # only G changes the depth directly
    state = mem.write(state, x, frame, pred, aux)   # after the prediction: store this frame

    x      [B, C, h, w]   current frame's tokens, projected to the memory width C
    delta  [B, C, h, w]   memory's message to the depth head (enters through zero-initialised layers)
    frame  dict: image [B,3,H,W] in [0,1], K [B,3,3], T_wc [B,4,4], t (int), log_canon [B] = log(f / f_canon)
    pred   dict: depth [B,1,H,W] metres, conf [B,1,H,W] in [0,1]  (both detached: memory stores
           what the model predicted, it does not push gradients back through old predictions)

    L  latent state      ConvGRU on the token grid. No pose.
    K  frame cache       tokens of the last N frames, read with cross-attention. No pose.
    G  3D points         explicit world-frame points written from lit, confident pixels; read by rendering
                         them into the current camera (z-buffer). Uses pose.
    P  learned pointers  a sparse set of (3D position, learned feature); read with attention over the
                         pointers nearest to each token in the image. Uses pose. After Point3R
                         (Wu et al., NeurIPS 2025), with given poses instead of predicted ones.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import pixel_centres, project, scale_intrinsics, unproject, world_to_camera


# ----------------------------------------------------------------------------------------------- helpers
def luminance(image: torch.Tensor) -> torch.Tensor:
    """[B,3,H,W] in [0,1] -> [B,1,H,W] (Rec. 709 weights on the image as the network sees it)."""
    w = image.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
    return (image * w).sum(1, keepdim=True)


def sincos_2d(h: int, w: int, dim: int, device=None) -> torch.Tensor:
    """Fixed 2D sine-cosine position code, [h*w, dim]."""
    assert dim % 4 == 0
    v, u = torch.meshgrid(torch.arange(h, device=device, dtype=torch.float32),
                          torch.arange(w, device=device, dtype=torch.float32), indexing="ij")
    omega = 1.0 / (10000 ** (torch.arange(dim // 4, device=device, dtype=torch.float32) / (dim // 4)))
    out = [torch.sin(u.reshape(-1, 1) * omega), torch.cos(u.reshape(-1, 1) * omega),
           torch.sin(v.reshape(-1, 1) * omega), torch.cos(v.reshape(-1, 1) * omega)]
    return torch.cat(out, dim=1)


class Mlp(nn.Module):
    def __init__(self, dim: int, ratio: float = 2.0):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, int(dim * ratio)), nn.Linear(int(dim * ratio), dim)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class MemoryBase(nn.Module):
    uses_pose = False

    def init_state(self, batch_size: int):
        raise NotImplementedError

    def fuse_depth(self, log_depth, conf_logit, aux, frame):
        return log_depth


# ------------------------------------------------------------------------------------------- L: ConvGRU
class LMemory(MemoryBase):
    """h_t = ConvGRU(x_t, h_{t-1}), h_0 = 0. The state lives on the current image grid."""

    def __init__(self, mem_dim: int, kernel: int = 3, **_):
        super().__init__()
        p = kernel // 2
        self.gates = nn.Conv2d(2 * mem_dim, 2 * mem_dim, kernel, 1, p)
        self.cand = nn.Conv2d(2 * mem_dim, mem_dim, kernel, 1, p)

    def init_state(self, batch_size: int):
        return None

    def read(self, state, x, frame):
        h = torch.zeros_like(x) if state is None else state
        z, r = torch.sigmoid(self.gates(torch.cat([x, h], 1))).chunk(2, dim=1)
        n = torch.tanh(self.cand(torch.cat([x, r * h], 1)))
        h_new = (1 - z) * h + z * n
        return h_new, dict(h=h_new)

    def write(self, state, x, frame, pred, aux):
        return aux["h"]


# --------------------------------------------------------------------------------------- K: frame cache
class KMemory(MemoryBase):
    """FIFO of the last `size` frames' tokens; the current tokens query them with cross-attention."""

    def __init__(self, mem_dim: int, size: int = 8, heads: int = 4, layers: int = 1, **_):
        super().__init__()
        self.size = size
        self.age = nn.Embedding(size, mem_dim)                             # 0 = previous frame
        self.norm_q = nn.ModuleList(nn.LayerNorm(mem_dim) for _ in range(layers))
        self.norm_m = nn.LayerNorm(mem_dim)
        self.attn = nn.ModuleList(nn.MultiheadAttention(mem_dim, heads, batch_first=True) for _ in range(layers))
        self.norm_f = nn.ModuleList(nn.LayerNorm(mem_dim) for _ in range(layers))
        self.mlp = nn.ModuleList(Mlp(mem_dim) for _ in range(layers))

    def init_state(self, batch_size: int):
        return []

    def read(self, state: List[torch.Tensor], x, frame):
        if len(state) == 0:
            return torch.zeros_like(x), {}
        B, C, h, w = x.shape
        pos = sincos_2d(h, w, C, x.device)
        q0 = x.flatten(2).transpose(1, 2)
        mem = torch.cat([self.norm_m(s) + pos + self.age.weight[len(state) - 1 - i]
                         for i, s in enumerate(state)], dim=1)             # newest has age 0
        z = q0
        for nq, attn, nf, mlp in zip(self.norm_q, self.attn, self.norm_f, self.mlp):
            z = z + attn(nq(z) + pos, mem, mem, need_weights=False)[0]
            z = z + mlp(nf(z))
        return (z - q0).transpose(1, 2).reshape(B, C, h, w), {}

    def write(self, state, x, frame, pred, aux):
        return (state + [x.flatten(2).transpose(1, 2)])[-self.size:]


# ----------------------------------------------------------------------------------------- G: 3D points
def merge_points(xyz, feat, conf, voxel: float):
    """All points that fall into the same voxel become one (confidence-weighted mean)."""
    q = torch.floor(xyz.detach() / voxel).long()
    q = q - q.min(0).values
    r = q.max(0).values + 1
    key = (q[:, 0] * r[1] + q[:, 1]) * r[2] + q[:, 2]
    uniq, inv = torch.unique(key, return_inverse=True)
    M = uniq.numel()
    w = conf.clamp(min=1e-4)
    sw = torch.zeros(M, device=xyz.device, dtype=xyz.dtype).index_add(0, inv, w)
    xyz_m = torch.zeros(M, 3, device=xyz.device, dtype=xyz.dtype).index_add(0, inv, xyz * w[:, None]) / sw[:, None]
    feat_m = torch.zeros(M, feat.shape[1], device=xyz.device, dtype=feat.dtype).index_add(0, inv, feat * w[:, None]) / sw[:, None]
    conf_m = torch.zeros(M, device=xyz.device, dtype=conf.dtype).scatter_reduce(0, inv, conf, "amax", include_self=False)
    return xyz_m, feat_m, conf_m


def render_points(xyz, feat, conf, K, T_wc, H: int, W: int, near: float = 0.05, z_tol: float = 0.03):
    """
    Z-buffer the points of one sample into a camera. Returns depth [1,H,W] (0 = nothing), mask [1,H,W],
    confidence [1,H,W], feature [C,H,W]. In every pixel only the points within z_tol of the nearest one
    are kept, and they are averaged with their confidence as weight.
    """
    C = feat.shape[1]
    u, v, z = project(world_to_camera(xyz, T_wc), K)
    ok = (z > near) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not ok.any():
        zero = xyz.new_zeros(1, H, W)
        return zero, zero.clone(), zero.clone(), xyz.new_zeros(C, H, W)
    idx = torch.floor(v[ok]).long().clamp(0, H - 1) * W + torch.floor(u[ok]).long().clamp(0, W - 1)
    z, f, c = z[ok], feat[ok], conf[ok]
    zmin = torch.full((H * W,), float("inf"), device=z.device, dtype=z.dtype).scatter_reduce(0, idx, z, "amin")
    front = z <= zmin[idx] * (1 + z_tol)
    idx, z, f, c = idx[front], z[front], f[front], c[front]
    w = c.clamp(min=1e-4)
    sw = torch.zeros(H * W, device=z.device, dtype=z.dtype).index_add(0, idx, w)
    hit = sw > 0
    den = sw.clamp(min=1e-8)
    depth = torch.zeros(H * W, device=z.device, dtype=z.dtype).index_add(0, idx, z * w) / den
    fmap = torch.zeros(H * W, C, device=z.device, dtype=f.dtype).index_add(0, idx, f * w[:, None]) / den[:, None]
    cmap = torch.zeros(H * W, device=z.device, dtype=c.dtype).scatter_reduce(0, idx, c, "amax", include_self=True)
    return (depth * hit).view(1, H, W), hit.to(z.dtype).view(1, H, W), cmap.view(1, H, W), fmap.t().reshape(C, H, W)


class PointStore:
    """Plain functions on a per-sample point set {xyz [N,3], feat [N,C], conf [N]} (used by G and pose-warp)."""

    @staticmethod
    def empty(feat_dim: int, device, dtype=torch.float32) -> Dict[str, torch.Tensor]:
        return dict(xyz=torch.zeros(0, 3, device=device, dtype=dtype),
                    feat=torch.zeros(0, feat_dim, device=device, dtype=dtype),
                    conf=torch.zeros(0, device=device, dtype=dtype))

    @staticmethod
    def add(st, xyz, feat, conf, voxel: float, decay: float, drop: float, cap: int):
        old_conf = st["conf"] * decay
        keep = old_conf >= drop
        xyz = torch.cat([st["xyz"][keep], xyz], 0)
        feat = torch.cat([st["feat"][keep], feat], 0)
        conf = torch.cat([old_conf[keep], conf], 0)
        if xyz.shape[0] == 0:
            return dict(xyz=xyz, feat=feat, conf=conf)
        xyz, feat, conf = merge_points(xyz, feat, conf, voxel)
        if xyz.shape[0] > cap:
            top = conf.topk(cap).indices
            xyz, feat, conf = xyz[top], feat[top], conf[top]
        return dict(xyz=xyz, feat=feat, conf=conf)


class GMemory(MemoryBase):
    uses_pose = True

    def __init__(self, mem_dim: int, feat_dim: int = 32, heads: int = 4, voxel: float = 0.05, decay: float = 0.95,
                 drop: float = 0.1, cap: int = 200_000, write_stride: int = 4, lit_thresh: float = 0.05,
                 sat_thresh: float = 0.98, conf_thresh: float = 0.5, log_range: Tuple[float, float] = (math.log(0.05), math.log(200.0)),
                 **_):
        super().__init__()
        self.feat_dim, self.voxel, self.decay, self.drop, self.cap = feat_dim, voxel, decay, drop, cap
        self.stride, self.lit, self.sat, self.gamma = write_stride, lit_thresh, sat_thresh, conf_thresh
        self.log_lo, self.log_span = log_range[0], log_range[1] - log_range[0]
        self.feat_proj = nn.Conv2d(mem_dim, feat_dim, 1)
        # hint encoder: rendered memory (4x the token grid) -> token grid
        self.hint = nn.Sequential(nn.Conv2d(feat_dim + 3, 64, 3, 1, 1), nn.GELU(),
                                  nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(),
                                  nn.Conv2d(128, mem_dim, 3, 2, 1))
        self.norm_q, self.norm_m = nn.LayerNorm(mem_dim), nn.LayerNorm(mem_dim)
        self.attn = nn.MultiheadAttention(mem_dim, heads, batch_first=True)
        # depth gate: how much to trust the remembered depth in each pixel
        self.gate = nn.Sequential(nn.Conv2d(5, 32, 3, 1, 1), nn.GELU(), nn.Conv2d(32, 32, 3, 1, 1), nn.GELU(),
                                  nn.Conv2d(32, 1, 1))
        nn.init.constant_(self.gate[-1].bias, -2.0)

    def init_state(self, batch_size: int):
        return [None] * batch_size

    def _norm_log(self, log_depth, frame):
        """metric log-depth -> [0,1] position inside the head's canonical log-depth range."""
        return (log_depth - frame["log_canon"].view(-1, 1, 1, 1) - self.log_lo) / self.log_span

    def read(self, state, x, frame):
        B, C, h, w = x.shape
        H, W = frame["image"].shape[-2:]
        Hr, Wr = 4 * h, 4 * w
        if all(s is None or s["xyz"].shape[0] == 0 for s in state):
            return torch.zeros_like(x), {}
        K_r = scale_intrinsics(frame["K"], Wr / W, Hr / H)
        D, M, Cm, Fm = [], [], [], []
        for b in range(B):
            st = state[b] if state[b] is not None else PointStore.empty(self.feat_dim, x.device, x.dtype)
            d, m, c, f = render_points(st["xyz"], st["feat"], st["conf"], K_r[b], frame["T_wc"][b], Hr, Wr)
            D.append(d); M.append(m); Cm.append(c); Fm.append(f)
        D, M, Cm, Fm = torch.stack(D), torch.stack(M), torch.stack(Cm), torch.stack(Fm)
        log_mem = torch.log(D.clamp(min=1e-3))
        hint = self.hint(torch.cat([self._norm_log(log_mem, frame) * M, M, Cm, Fm], dim=1))   # [B,C,h,w]
        pos = sincos_2d(h, w, C, x.device)
        q = self.norm_q(x.flatten(2).transpose(1, 2)) + pos
        m = hint.flatten(2).transpose(1, 2)
        m = m + self.attn(q, self.norm_m(m) + pos, m, need_weights=False)[0]
        cover = F.avg_pool2d(M, 4)                                         # share of each token that memory covers
        delta = m.transpose(1, 2).reshape(B, C, h, w) * cover
        return delta, dict(hint_depth=D, hint_mask=M, hint_conf=Cm, log_mem=log_mem)

    def fuse_depth(self, log_depth, conf_logit, aux, frame):
        """D = D_img + g * (D_mem - D_img), in log-depth, only where memory has a point."""
        if "hint_mask" not in aux:
            return log_depth
        M, log_mem = aux["hint_mask"], aux["log_mem"]
        size = M.shape[-2:]
        log_img = F.adaptive_avg_pool2d(log_depth, size)
        conf_img = F.adaptive_avg_pool2d(torch.sigmoid(conf_logit), size)
        g = torch.sigmoid(self.gate(torch.cat([self._norm_log(log_img, frame), self._norm_log(log_mem, frame) * M,
                                               M, aux["hint_conf"], conf_img], dim=1))) * M
        aux["gate"] = g
        res = g * (log_mem - log_img)
        return log_depth + F.interpolate(res, size=log_depth.shape[-2:], mode="bilinear", align_corners=False)

    def write(self, state, x, frame, pred, aux):
        B, C, h, w = x.shape
        s = self.stride
        pts = unproject(pred["depth"], frame["K"], frame["T_wc"])[:, s // 2::s, s // 2::s]     # [B,Hs,Ws,3]
        depth = pred["depth"][:, 0, s // 2::s, s // 2::s]
        conf = pred["conf"][:, 0, s // 2::s, s // 2::s]
        lum = F.avg_pool2d(luminance(frame["image"]), s)[:, 0]
        ok = (lum > self.lit) & (lum < self.sat) & (conf > self.gamma) & (depth > 0)
        feat = F.interpolate(self.feat_proj(x), size=depth.shape[-2:], mode="nearest").permute(0, 2, 3, 1)
        out = []
        for b in range(B):
            st = state[b] if state[b] is not None else PointStore.empty(self.feat_dim, x.device, x.dtype)
            out.append(PointStore.add(st, pts[b][ok[b]].detach(), feat[b][ok[b]], conf[b][ok[b]].detach(),
                                      self.voxel, self.decay, self.drop, self.cap))
        return out


# ---------------------------------------------------------------------------------- P: learned pointers
class PMemory(MemoryBase):
    uses_pose = True

    def __init__(self, mem_dim: int, heads: int = 4, k: int = 16, cap: int = 16_384, merge_ratio: float = 0.5,
                 lit_thresh: float = 0.05, sat_thresh: float = 0.98, conf_thresh: float = 0.5,
                 log_range: Tuple[float, float] = (math.log(0.05), math.log(200.0)), **_):
        super().__init__()
        assert mem_dim % heads == 0
        self.dim, self.heads, self.k, self.cap, self.merge_ratio = mem_dim, heads, k, cap, merge_ratio
        self.lit, self.sat, self.gamma = lit_thresh, sat_thresh, conf_thresh
        self.log_lo, self.log_span = log_range[0], log_range[1] - log_range[0]
        self.write_net = nn.Sequential(nn.LayerNorm(mem_dim), nn.Linear(mem_dim, mem_dim), nn.GELU(),
                                       nn.Linear(mem_dim, mem_dim))
        self.rel = nn.Sequential(nn.Linear(4, mem_dim), nn.GELU(), nn.Linear(mem_dim, mem_dim))
        self.norm_q, self.norm_p = nn.LayerNorm(mem_dim), nn.LayerNorm(mem_dim)
        self.q, self.kk, self.v = nn.Linear(mem_dim, mem_dim), nn.Linear(mem_dim, mem_dim), nn.Linear(mem_dim, mem_dim)
        self.proj = nn.Linear(mem_dim, mem_dim)
        self.norm_f, self.mlp = nn.LayerNorm(mem_dim), Mlp(mem_dim)

    def init_state(self, batch_size: int):
        return [None] * batch_size

    def read(self, state, x, frame):
        B, C, h, w = x.shape
        H, W = frame["image"].shape[-2:]
        if all(s is None or s["pos"].shape[0] == 0 for s in state):
            return torch.zeros_like(x), {}
        K_t = scale_intrinsics(frame["K"], w / W, h / H)                   # intrinsics of the token grid
        uc, vc = pixel_centres(h, w, x.device, x.dtype)
        uc, vc = uc.reshape(-1), vc.reshape(-1)
        tok = self.norm_q(x.flatten(2).transpose(1, 2))
        out = []
        for b in range(B):
            st = state[b]
            if st is None or st["pos"].shape[0] == 0:
                out.append(x.new_zeros(h * w, C)); continue
            u, v, z = project(world_to_camera(st["pos"], frame["T_wc"][b]), K_t[b])
            ok = z > 0.1
            if not ok.any():
                out.append(x.new_zeros(h * w, C)); continue
            d2 = (u[None] - uc[:, None]) ** 2 + (v[None] - vc[:, None]) ** 2
            d2 = d2.masked_fill(~ok[None], float("inf"))
            dist, idx = d2.topk(min(self.k, d2.shape[1]), dim=1, largest=False)            # [hw,k]
            valid = torch.isfinite(dist)
            zn = (torch.log(z.clamp(min=0.1)) - frame["log_canon"][b] - self.log_lo) / self.log_span
            age = ((frame["t"] - st["last"]).to(x.dtype) / 8.0).clamp(max=4.0)
            rel = torch.stack([((u[idx] - uc[:, None]) / w).clamp(-2, 2), ((v[idx] - vc[:, None]) / h).clamp(-2, 2),
                               zn[idx], age[idx]], dim=-1)
            mem = self.norm_p(st["feat"])[idx] + self.rel(rel)                              # [hw,k,C]
            n, k = idx.shape
            q = self.q(tok[b]).view(n, self.heads, -1)
            kk = self.kk(mem).view(n, k, self.heads, -1)
            vv = self.v(mem).view(n, k, self.heads, -1)
            score = torch.einsum("nhd,nkhd->nhk", q, kk) / math.sqrt(q.shape[-1])
            score = score.masked_fill(~valid[:, None, :], float("-inf"))
            o = self.proj(torch.einsum("nhk,nkhd->nhd", torch.softmax(score, dim=-1), vv).reshape(n, C))
            out.append(o + self.mlp(self.norm_f(o)))
        return torch.stack(out).transpose(1, 2).reshape(B, C, h, w), {}

    def write(self, state, x, frame, pred, aux):
        B, C, h, w = x.shape
        H, W = frame["image"].shape[-2:]
        ph, pw = H // h, W // w
        K_t = scale_intrinsics(frame["K"], w / W, h / H)
        depth = torch.exp(F.avg_pool2d(torch.log(pred["depth"].clamp(min=1e-3)), (ph, pw)))    # one depth per token
        conf = F.avg_pool2d(pred["conf"], (ph, pw))[:, 0]
        lum = F.avg_pool2d(luminance(frame["image"]), (ph, pw))[:, 0]
        ok = (lum > self.lit) & (lum < self.sat) & (conf > self.gamma)
        pos = unproject(depth, K_t, frame["T_wc"]).detach()                                    # [B,h,w,3]
        feat = self.write_net(x.flatten(2).transpose(1, 2)).view(B, h, w, C)
        radius = self.merge_ratio * depth[:, 0] / K_t[:, 0, 0].view(B, 1, 1)                   # half a token wide
        t = int(frame["t"])
        out = []
        for b in range(B):
            new_p, new_f, new_r = pos[b][ok[b]], feat[b][ok[b]], radius[b][ok[b]].detach()
            st = state[b]
            if st is None or st["pos"].shape[0] == 0:
                st = dict(pos=new_p, feat=new_f, last=torch.full((new_p.shape[0],), t, device=x.device))
            elif new_p.shape[0] > 0:
                md, mi = torch.cdist(new_p, st["pos"]).min(dim=1)
                fuse = md < new_r
                N = st["pos"].shape[0]
                cnt = torch.zeros(N, device=x.device, dtype=x.dtype).index_add(0, mi[fuse], torch.ones_like(md[fuse]))
                fsum = torch.zeros(N, C, device=x.device, dtype=x.dtype).index_add(0, mi[fuse], new_f[fuse])
                psum = torch.zeros(N, 3, device=x.device, dtype=x.dtype).index_add(0, mi[fuse], new_p[fuse])
                last = torch.where(cnt > 0, torch.full_like(st["last"], t), st["last"])
                st = dict(pos=torch.cat([(st["pos"] + psum) / (1 + cnt)[:, None], new_p[~fuse]], 0),
                          feat=torch.cat([(st["feat"] + fsum) / (1 + cnt)[:, None], new_f[~fuse]], 0),
                          last=torch.cat([last, torch.full(((~fuse).sum().item(),), t, device=x.device)], 0))
            if st["pos"].shape[0] > self.cap:                                                  # forget the stalest
                keep = st["last"].topk(self.cap).indices
                st = {k_: v_[keep] for k_, v_ in st.items()}
            out.append(st)
        return out


MEMORIES = dict(L=LMemory, K=KMemory, G=GMemory, P=PMemory)
