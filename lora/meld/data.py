"""
Loader for drives in the MELD format written by omnilrs/convert_drive.py:

    <root>/<drive>/rgb/000000.png  depth/000000.png (uint16 mm)  shadow/000000.png  poses.npy  frames.npz  meta.json

Train / validation split is BY WORLD (terrain), never by frame: two drives over the same terrain always end
up on the same side, so validation terrain is never seen in training.

Two kinds of training clip:
  * one-pass clip : `clip_len` frames from one leg, with a random frame step of 1..max_stride
  * revisit clip  : first half from the first pass, second half from the second pass over the same ground
                    (the sun has moved in between). Only these clips contain ground that was lit earlier
                    and is in shadow now, which is what a memory needs to learn from.
"""
from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


def list_drives(root: str) -> List[str]:
    return sorted(os.path.dirname(p) for p in glob.glob(os.path.join(root, "*", "poses.npy")))


def split_drives(drives: List[str], split: str, val_every: int = 10) -> List[str]:
    """Every `val_every`-th world (in sorted order) is validation. split: train | val | all."""
    if split == "all":
        return drives
    world = {d: json.load(open(os.path.join(d, "meta.json")))["world_id"] for d in drives}
    worlds = sorted(set(world.values()))
    val_worlds = set(worlds[val_every - 1:: val_every])
    keep = [d for d in drives if (world[d] in val_worlds) == (split == "val")]
    if not keep:
        raise RuntimeError(f"split '{split}' is empty: {len(worlds)} worlds found, need at least {val_every}")
    return keep


def load_frame(ddir: str, k: int, K: np.ndarray, size: int) -> Dict[str, np.ndarray]:
    """One frame, centre-cropped to a square and resized to size x size. K is adjusted to match."""
    rgb = cv2.cvtColor(cv2.imread(os.path.join(ddir, "rgb", f"{k:06d}.png"), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    depth = cv2.imread(os.path.join(ddir, "depth", f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
    shadow = cv2.imread(os.path.join(ddir, "shadow", f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
    H, W = depth.shape
    s = min(H, W)
    y0, x0 = (H - s) // 2, (W - s) // 2
    K = K.astype(np.float64).copy()
    K[0, 2] -= x0
    K[1, 2] -= y0
    K[:2] *= size / s
    crop = lambda a: a[y0:y0 + s, x0:x0 + s]
    rgb = cv2.resize(crop(rgb), (size, size), interpolation=cv2.INTER_AREA if size < s else cv2.INTER_LINEAR)
    depth = cv2.resize(crop(depth), (size, size), interpolation=cv2.INTER_NEAREST)      # never blend depths
    shadow = cv2.resize(crop(shadow), (size, size), interpolation=cv2.INTER_NEAREST)
    return dict(image=rgb.astype(np.float32) / 255.0, depth=depth.astype(np.float32) / 1000.0, shadow=shadow > 0, K=K)


class Drive:
    def __init__(self, ddir: str):
        self.dir = ddir
        self.T = np.load(os.path.join(ddir, "poses.npy")).astype(np.float64)
        f = np.load(os.path.join(ddir, "frames.npz"))
        self.K, self.leg, self.valid = f["K"], f["leg"].astype(int), f["valid_frame"].astype(bool)
        self.n = len(self.T)
        fwd = self.T[:, :3, 2].copy()
        fwd[:, 2] = 0.0
        fwd /= np.maximum(np.linalg.norm(fwd, axis=1, keepdims=True), 1e-6)
        self.lookat = self.T[:, :2, 3] + 3.0 * fwd[:, :2]                  # ground point ~3 m ahead of the camera
        self.legs = [np.where(self.leg == l)[0] for l in np.unique(self.leg)]

    def get(self, idx: List[int], size: int) -> Dict[str, torch.Tensor]:
        fr = [load_frame(self.dir, int(k), self.K[k], size) for k in idx]
        T = self.T[idx].copy()
        T[:, :3, 3] -= T[0, :3, 3]                                         # small numbers for float32
        return dict(image=torch.from_numpy(np.stack([f["image"] for f in fr])).permute(0, 3, 1, 2).contiguous(),
                    depth=torch.from_numpy(np.stack([f["depth"] for f in fr]))[:, None],
                    shadow=torch.from_numpy(np.stack([f["shadow"] for f in fr]))[:, None],
                    K=torch.from_numpy(np.stack([f["K"] for f in fr])).float(), T_wc=torch.from_numpy(T).float(),
                    leg=torch.from_numpy(self.leg[idx]))


class DriveClips(Dataset):
    def __init__(self, root: str, split: str = "train", clip_len: int = 8, size: int = 384, max_stride: int = 16,
                 p_revisit: float = 0.5, val_every: int = 10, clips_per_epoch: int = 10000, augment=None, seed: int = 0):
        self.drives = [Drive(d) for d in split_drives(list_drives(root), split, val_every)]
        if not self.drives:
            raise RuntimeError(f"no drives found under {root}")
        self.clip_len, self.size, self.max_stride, self.p_revisit = clip_len, size, max_stride, p_revisit
        self.n_clips, self.augment, self.seed, self.epoch = clips_per_epoch, augment, seed, 0
        self.weights = np.array([d.valid.sum() for d in self.drives], dtype=np.float64)
        self.weights /= self.weights.sum()

    def __len__(self):
        return self.n_clips

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    @staticmethod
    def _window(frames: np.ndarray, n: int, stride: int, centre: Optional[int], rng) -> Optional[np.ndarray]:
        """n positions in `frames`, `stride` apart; around position `centre` if given, else anywhere."""
        span = (n - 1) * stride
        if span >= len(frames):
            return None
        start = rng.integers(0, len(frames) - span) if centre is None else int(np.clip(centre - span // 2, 0, len(frames) - span - 1))
        return frames[start + stride * np.arange(n)]

    def sample_indices(self, rng) -> tuple:
        for _ in range(100):
            d = self.drives[rng.choice(len(self.drives), p=self.weights)]
            stride = int(rng.integers(1, self.max_stride + 1))
            if len(d.legs) > 1 and rng.random() < self.p_revisit:
                n0 = self.clip_len // 2
                a = self._window(d.legs[0], n0, stride, None, rng)
                if a is None:
                    continue
                target = d.lookat[a].mean(0)
                j = int(np.argmin(np.linalg.norm(d.lookat[d.legs[1]] - target, axis=1)))
                b = self._window(d.legs[1], self.clip_len - n0, stride, j, rng)
                idx = None if b is None else np.concatenate([a, b])
            else:
                idx = self._window(d.legs[int(rng.integers(len(d.legs)))], self.clip_len, stride, None, rng)
            if idx is not None and d.valid[idx].all():
                return d, idx
        raise RuntimeError("could not sample a clip: drives are too short for this clip length")

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        rng = np.random.default_rng([self.seed, self.epoch, i])
        d, idx = self.sample_indices(rng)
        item = d.get(list(idx), self.size)
        if self.augment is not None:
            g = torch.Generator().manual_seed(int(rng.integers(2 ** 31)))
            item["image"] = self.augment(item["image"], g)
        return item


class DriveSequence(Dataset):
    """All frames of one drive, in order (for evaluation). Item k is frame k * stride."""

    def __init__(self, ddir: str, size: int = 384, stride: int = 1):
        self.drive, self.size = Drive(ddir), size
        self.idx = np.arange(0, self.drive.n, stride)
        self.t0 = self.drive.T[0, :3, 3].copy()

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        k = int(self.idx[i])
        item = self.drive.get([k], self.size)
        out = {key: v[0] for key, v in item.items()}
        T = self.drive.T[k].copy()
        T[:3, 3] -= self.t0                                                # one origin for the whole drive
        out["T_wc"] = torch.from_numpy(T).float()
        out["valid_frame"] = torch.tensor(bool(self.drive.valid[k]))
        return out


# ------------------------------------------------------------------------------------------ real epochs
"""
EpochClips: training in REAL epochs. In every epoch each valid training frame is a loss target EXACTLY once.

How one epoch is cut (all from a seed, so it can be rebuilt exactly on resume):
  * each drive gets one random frame step s (1..max_stride, smaller if its legs are short)
  * every leg is cut into blocks of 4*s consecutive valid frames; a block gives s "tiles" of 4 frames
    (offsets r, r+s, r+2s, r+3s for r = 0..s-1), so the tiles of a block cover each of its frames once
  * revisit clips: with probability p_revisit a block of leg 0 is joined with the nearest unused block of
    leg 1 (by where the camera looks), giving s clips "4 frames first pass + 4 frames second pass"
  * other blocks are joined with the next block of the same leg: s continuous 8-frame clips of step s
  * what is left over (end of a leg, a block without a partner) is covered by extra clips; any frame that
    appears in such a clip for the second time is CONTEXT ONLY: its depth label is removed (set to 0, which
    the loss ignores), so it is still never a training target twice
Frames flagged valid_frame = False are never used (as before). `epoch_stats` proves the "exactly once" claim.
"""
import hashlib


def _tiles(block: np.ndarray, s: int) -> List[np.ndarray]:
    return [block[r::s] for r in range(s)]


class EpochClips(Dataset):
    def __init__(self, root: str, split: str = "train", clip_len: int = 8, size: int = 384, max_stride: int = 16,
                 p_revisit: float = 0.5, epochs: int = 1, val_every: int = 10, augment=None, seed: int = 0):
        assert clip_len == 8, "the epoch plan is written for 8-frame clips (4 + 4)"
        self.drives = [Drive(d) for d in split_drives(list_drives(root), split, val_every)]
        if not self.drives:
            raise RuntimeError(f"no drives found under {root}")
        self.clip_len, self.size, self.max_stride, self.p_revisit = clip_len, size, max_stride, p_revisit
        self.augment, self.seed, self.epoch = augment, seed, 0
        self.plans = [self._plan(e) for e in range(epochs)]

    # ------------------------------------------------------------------ plan
    def _drive_clips(self, di: int, rng) -> List[tuple]:
        d = self.drives[di]
        legs = [l[d.valid[l]] for l in d.legs]                              # valid frames only, in time order
        n_min = min((len(l) for l in legs if len(l) >= 8), default=0)
        s = int(rng.integers(1, self.max_stride + 1))
        s = max(1, min(s, n_min // 8)) if n_min else 1
        clips, used = [], set()                                          # clip = (idx[8], target[8], kind)

        def add(frames: np.ndarray, kind: str):
            tgt = np.array([int(f) not in used for f in frames])
            # a frame repeated inside the same clip is a target only at its first place
            seen_here = set()
            for j, f in enumerate(frames):
                if int(f) in seen_here:
                    tgt[j] = False
                seen_here.add(int(f))
            used.update(int(f) for f in frames)
            clips.append((di, frames.astype(np.int64), tgt, kind, s))

        blocks = []                                                        # (leg, start pos, frames)
        for li, l in enumerate(legs):
            nb = len(l) // (4 * s)
            blocks.append([l[b * 4 * s:(b + 1) * 4 * s] for b in range(nb)])
        free = [[True] * len(b) for b in blocks]
        # revisit: leg 0 block + nearest free leg 1 block
        if len(blocks) > 1 and blocks[0] and blocks[1]:
            centre = lambda blk: d.lookat[blk].mean(0)
            c1 = np.stack([centre(b) for b in blocks[1]])
            for i in rng.permutation(len(blocks[0])):
                if rng.random() >= self.p_revisit:
                    continue
                dist = np.linalg.norm(c1 - centre(blocks[0][i]), axis=1)
                dist[~np.array(free[1])] = np.inf
                j = int(np.argmin(dist))
                if not np.isfinite(dist[j]):
                    break
                free[0][i] = free[1][j] = False
                for a, b in zip(_tiles(blocks[0][i], s), _tiles(blocks[1][j], s)):
                    add(np.concatenate([a, b]), "revisit")
        # one-pass: join neighbouring free blocks of the same leg (continuous, step s)
        for li, bl in enumerate(blocks):
            k = 0
            while k < len(bl):
                if free[li][k] and k + 1 < len(bl) and free[li][k + 1]:
                    free[li][k] = free[li][k + 1] = False
                    for t in _tiles(np.concatenate([bl[k], bl[k + 1]]), s):
                        add(t, "one_pass")
                    k += 2
                else:
                    k += 1
        # leftovers: free single blocks, then the tail of each leg, with consecutive frames (step 1)
        for li, l in enumerate(legs):
            rest = np.array([f for f in l if int(f) not in used], dtype=np.int64)
            pos = {int(f): p for p, f in enumerate(l)}
            while len(rest):
                if len(l) >= 8:
                    p = pos[int(rest[0])]
                    start = min(p, len(l) - 8)
                    frames = l[start:start + 8]
                else:                                                      # very short leg: repeat frames
                    frames = np.resize(l, 8)
                add(frames, "leftover")
                rest = np.array([f for f in rest if int(f) not in used], dtype=np.int64)
        return clips

    def _plan(self, epoch: int) -> List[tuple]:
        rng = np.random.default_rng([self.seed, 7919, epoch])
        clips = []
        for di in range(len(self.drives)):
            clips += self._drive_clips(di, rng)
        order = rng.permutation(len(clips))
        return [clips[i] for i in order]

    def plan_hash(self) -> str:
        h = hashlib.sha256()
        for plan in self.plans:
            for di, idx, tgt, _, _ in plan:
                h.update(np.int64(di).tobytes()); h.update(idx.tobytes()); h.update(tgt.tobytes())
        return h.hexdigest()[:16]

    def epoch_stats(self, epoch: int) -> Dict[str, float]:
        """Proof for one epoch: how often each valid frame is a training target (must be exactly 1)."""
        count: Dict[tuple, int] = {}
        slots = context = 0
        kinds: Dict[str, int] = {}
        strides: Dict[int, int] = {}
        gaps = []
        for di, idx, tgt, kind, s in self.plans[epoch]:
            slots += len(idx); context += int((~tgt).sum())
            kinds[kind] = kinds.get(kind, 0) + 1
            strides[s] = strides.get(s, 0) + 1
            for f, t in zip(idx, tgt):
                if t:
                    count[(di, int(f))] = count.get((di, int(f)), 0) + 1
            if kind == "revisit":
                d = self.drives[di]
                gaps.append(float(np.linalg.norm(d.lookat[idx[:4]].mean(0) - d.lookat[idx[4:]].mean(0))))
        valid = {(di, int(f)) for di, d in enumerate(self.drives) for f in np.where(d.valid)[0]}
        n_invalid = sum(int((~d.valid).sum()) for d in self.drives)
        return dict(epoch=epoch, clips=len(self.plans[epoch]), valid_frames=len(valid),
                    targets_exactly_once=sum(1 for k in valid if count.get(k, 0) == 1),
                    never=sum(1 for k in valid if count.get(k, 0) == 0),
                    more_than_once=sum(1 for v in count.values() if v > 1),
                    not_valid_but_target=sum(1 for k in count if k not in valid),
                    excluded_invalid_frames=n_invalid,
                    context_only_share=round(context / max(slots, 1), 4),
                    clip_kinds=kinds, revisit_share=round(kinds.get("revisit", 0) / max(len(self.plans[epoch]), 1), 3),
                    revisit_lookat_gap_median_m=round(float(np.median(gaps)), 2) if gaps else None,
                    strides=dict(sorted(strides.items())))

    # ------------------------------------------------------------------ data
    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return len(self.plans[self.epoch])

    def __getitem__(self, i: int) -> Dict[str, torch.Tensor]:
        di, idx, tgt, _, _ = self.plans[self.epoch][i]
        item = self.drives[di].get(list(idx), self.size)
        item["depth"] = item["depth"] * torch.from_numpy(tgt.astype(np.float32))[:, None, None, None]   # context-only frames: no label
        item["target"] = torch.from_numpy(tgt)
        if self.augment is not None:
            rng = np.random.default_rng([self.seed, self.epoch, i])
            g = torch.Generator().manual_seed(int(rng.integers(2 ** 31)))
            item["image"] = self.augment(item["image"], g)
        return item
