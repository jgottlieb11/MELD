"""
MELD = frozen V-JEPA 2.1 encoder (+ optional LoRA) + depth head + one memory (none / L / K / G / P).

    out = model(images, K, T_wc)
        images [B,T,3,H,W] in [0,1]   H, W multiples of 16 (384 x 384 by default)
        K      [B,T,3,3]              pinhole intrinsics of these (already resized) images
        T_wc   [B,T,4,4]              camera-to-world, OpenCV axes (ignored by `none`, L and K)
    out["log_depth"]  [B,T,1,H,W]     natural log of metric planar depth
    out["conf_logit"] [B,T,1,H,W]     sigmoid(.) = probability that the depth is within 25 % of the truth

Frames are processed in order; the memory is empty at the first frame of every clip.

Canonical camera: the head predicts depth for a camera with focal length `canon_focal` and the result is
rescaled by f / canon_focal (Yin et al., "Metric3D", ICCV 2023). Without this, images taken with different
fields of view give contradictory metric depth labels for the same picture.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .head import DPTHead, LinearHead
from .memory import MEMORIES

LORA_KEYS = (".A_q.", ".B_q.", ".A_v.", ".B_v.")


class MELD(nn.Module):
    def __init__(self, backbone: nn.Module, variant: str = "none", head: str = "dpt", mem_dim: int = 256,
                 canon_focal: float = 384.0, d_min: float = 0.05, d_max: float = 200.0,
                 head_kwargs: Optional[dict] = None, mem_kwargs: Optional[dict] = None):
        super().__init__()
        assert variant in ("none", "L", "K", "G", "P"), variant
        assert head in ("dpt", "linear")
        assert not (head == "linear" and variant != "none"), "the linear probe has no memory input"
        self.backbone, self.variant, self.canon_focal = backbone, variant, canon_focal
        self.config = dict(variant=variant, head=head, mem_dim=mem_dim, canon_focal=canon_focal, d_min=d_min,
                           d_max=d_max, head_kwargs=head_kwargs or {}, mem_kwargs=mem_kwargs or {})
        C = backbone.embed_dim
        use_mem = variant != "none"
        Head = DPTHead if head == "dpt" else LinearHead
        self.head = Head(in_dim=C, mem_dim=mem_dim if use_mem else 0, d_min=d_min, d_max=d_max, **(head_kwargs or {}))
        if use_mem:
            self.mem_proj = nn.Sequential(nn.Linear(4 * C, mem_dim), nn.LayerNorm(mem_dim))
            self.memory = MEMORIES[variant](mem_dim, log_range=(math.log(d_min), math.log(d_max)), **(mem_kwargs or {}))
        else:
            self.mem_proj, self.memory = None, None

    # ------------------------------------------------------------------------------------- parameters
    def param_groups(self, lr_lora: float, lr_new: float, weight_decay: float = 0.01) -> List[dict]:
        lora = [p for n, p in self.named_parameters() if p.requires_grad and n.startswith("backbone.")]
        new = [p for n, p in self.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
        groups = [dict(params=new, lr=lr_new, weight_decay=weight_decay, name="head+memory")]
        if lora:
            groups.append(dict(params=lora, lr=lr_lora, weight_decay=0.0, name="lora"))
        return groups

    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        """Everything except the frozen encoder weights (those come from the official checkpoint)."""
        return {k: v for k, v in self.state_dict().items()
                if not k.startswith("backbone.") or any(s in k for s in LORA_KEYS)}

    def load_trainable(self, sd: Dict[str, torch.Tensor], allow_missing: bool = False) -> List[str]:
        own = self.trainable_state_dict()
        unexpected = [k for k in sd if k not in own]
        missing = [k for k in own if k not in sd]
        if unexpected or (missing and not allow_missing):
            raise RuntimeError(f"checkpoint does not match the model. unexpected: {unexpected[:5]} missing: {missing[:5]}")
        self.load_state_dict(sd, strict=False)
        return missing

    # ---------------------------------------------------------------------------------------- forward
    def step(self, levels: List[torch.Tensor], hw, frame: dict, state, write_depth: Optional[torch.Tensor] = None):
        """One frame. `levels` are this frame's four token maps. Returns (output dict, new memory state)."""
        H, W = frame["image"].shape[-2:]
        frame["log_canon"] = torch.log(0.5 * (frame["K"][:, 0, 0] + frame["K"][:, 1, 1]) / self.canon_focal)
        delta, aux, x = None, {}, None
        if self.memory is not None:
            B = levels[0].shape[0]
            x = self.mem_proj(torch.cat(levels, dim=-1)).transpose(1, 2).reshape(B, -1, hw[0], hw[1])
            delta, aux = self.memory.read(state, x, frame)
        log_canon, conf_logit = self.head(levels, hw, (H, W), delta)
        log_img = log_canon + frame["log_canon"].view(-1, 1, 1, 1)
        log_depth = self.memory.fuse_depth(log_img, conf_logit, aux, frame) if self.memory is not None else log_img
        out = dict(log_depth=log_depth, log_depth_img=log_img, conf_logit=conf_logit)
        for k in ("hint_depth", "hint_mask", "gate"):
            if k in aux:
                out[k] = aux[k]
        if self.memory is not None:
            if write_depth is not None:                                    # diagnostic only: true depth, full trust
                pred = dict(depth=write_depth, conf=(write_depth > 0).to(log_depth.dtype))
            else:
                pred = dict(depth=torch.exp(log_depth.detach()), conf=torch.sigmoid(conf_logit.detach()))
            state = self.memory.write(state, x, frame, pred, aux)
        return out, state

    def init_state(self, batch_size: int):
        return self.memory.init_state(batch_size) if self.memory is not None else None

    def forward(self, images: torch.Tensor, K: torch.Tensor, T_wc: Optional[torch.Tensor] = None,
                oracle_depth: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        `oracle_depth` [B,T,1,H,W]: if given, the memory stores the TRUE depth instead of the predicted one.
        This is an upper-bound diagnostic ("how good could memory be with perfect writes?"). It must never
        be reported as a MELD result.
        """
        B, T = images.shape[:2]
        if T_wc is None:
            assert self.memory is None or not self.memory.uses_pose, f"memory {self.variant} needs camera poses"
            T_wc = torch.eye(4, device=images.device, dtype=images.dtype).expand(B, T, 4, 4)
        levels, hw = self.backbone(images.flatten(0, 1))
        levels = [l.unflatten(0, (B, T)) for l in levels]
        state = self.init_state(B)
        outs: List[dict] = []
        for t in range(T):
            frame = dict(image=images[:, t], K=K[:, t], T_wc=T_wc[:, t], t=t)
            o, state = self.step([l[:, t] for l in levels], hw, frame, state,
                                 oracle_depth[:, t] if oracle_depth is not None else None)
            outs.append(o)
        keys = ["log_depth", "conf_logit"] + (["log_depth_img"] if self.variant == "G" else [])
        res = {k: torch.stack([o[k] for o in outs], dim=1) for k in keys}
        res["frames"] = outs
        return res


def build_model(args, device="cpu") -> MELD:
    """args: variant, head, lora_rank, lora_blocks, vjepa_repo, vjepa_ckpt, dummy_backbone, mem_dim, canon_focal."""
    from .backbone import DummyBackbone, VJEPA21Backbone
    if getattr(args, "dummy_backbone", False):
        backbone = DummyBackbone()
    else:
        backbone = VJEPA21Backbone(args.vjepa_repo, args.vjepa_ckpt, lora_rank=args.lora_rank,
                                   lora_blocks=args.lora_blocks, amp=getattr(args, "amp", "none"),
                                   encoder=getattr(args, "encoder", "vitl"))
    head_kwargs = dict(features=32, out_channels=(32, 32, 64, 64)) if getattr(args, "dummy_backbone", False) and args.head == "dpt" else {}
    mem_dim = 32 if getattr(args, "dummy_backbone", False) else args.mem_dim
    return MELD(backbone, variant=args.variant, head=args.head, mem_dim=mem_dim, canon_focal=args.canon_focal,
                head_kwargs=head_kwargs).to(device)
