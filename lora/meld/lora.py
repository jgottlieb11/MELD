"""
LoRA for the V-JEPA 2.1 encoder (Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models", ICLR 2022).

V-JEPA 2.1 attention uses one fused layer `qkv = nn.Linear(dim, 3*dim)` whose output is split in the order
query, key, value. LoRA is added to the query and value parts only (the setting of the LoRA paper):

    qkv(x)  ->  qkv(x) + scale * [ B_q A_q x ,  0 ,  B_v A_v x ]

B starts at zero, so the wrapped encoder gives exactly the original output until training changes it.
"""
from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn


class LoRAQKV(nn.Module):
    def __init__(self, qkv: nn.Linear, rank: int, alpha: float):
        super().__init__()
        assert qkv.out_features == 3 * qkv.in_features, "expected a fused qkv layer"
        self.qkv = qkv
        self.dim, self.rank, self.scale = qkv.in_features, rank, alpha / rank
        for p in self.qkv.parameters():
            p.requires_grad_(False)
        self.A_q = nn.Linear(self.dim, rank, bias=False)
        self.B_q = nn.Linear(rank, self.dim, bias=False)
        self.A_v = nn.Linear(self.dim, rank, bias=False)
        self.B_v = nn.Linear(rank, self.dim, bias=False)
        for A in (self.A_q, self.A_v):
            nn.init.kaiming_uniform_(A.weight, a=math.sqrt(5))
        for B in (self.B_q, self.B_v):
            nn.init.zeros_(B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.qkv(x)
        dq = self.B_q(self.A_q(x)) * self.scale
        dv = self.B_v(self.A_v(x)) * self.scale
        return out + torch.cat([dq, torch.zeros_like(dq), dv], dim=-1)

    @torch.no_grad()
    def merged_linear(self) -> nn.Linear:
        """A plain nn.Linear with the LoRA update folded in (same outputs, no extra cost at test time)."""
        lin = nn.Linear(self.dim, 3 * self.dim, bias=self.qkv.bias is not None)
        lin.weight.copy_(self.qkv.weight)
        if self.qkv.bias is not None:
            lin.bias.copy_(self.qkv.bias)
        lin.weight[: self.dim] += self.scale * self.B_q.weight @ self.A_q.weight
        lin.weight[2 * self.dim:] += self.scale * self.B_v.weight @ self.A_v.weight
        return lin.to(self.qkv.weight.device)


def add_lora(encoder: nn.Module, rank: int, num_blocks: int, alpha: float | None = None) -> List[int]:
    """Wrap `attn.qkv` of the last `num_blocks` transformer blocks. Returns the wrapped block indices."""
    blocks = encoder.blocks
    idx = list(range(len(blocks) - num_blocks, len(blocks)))
    for i in idx:
        attn = blocks[i].attn
        if isinstance(attn.qkv, LoRAQKV):
            raise RuntimeError("LoRA was already added to this encoder")
        attn.qkv = LoRAQKV(attn.qkv, rank, alpha if alpha is not None else float(rank))
    return idx


def merge_lora(encoder: nn.Module) -> None:
    for blk in encoder.blocks:
        if isinstance(blk.attn.qkv, LoRAQKV):
            blk.attn.qkv = blk.attn.qkv.merged_linear()
