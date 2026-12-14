"""
V-JEPA 2.1 ViT-L/16 or ViT-B/16 (384 px) as a frozen image encoder, with optional LoRA.

  encoder="vitl"  vjepa2_1_vit_large_384, 24 blocks, width 1024, levels [5, 11, 17, 23], ~304M weights
  encoder="vitb"  vjepa2_1_vit_base_384,  12 blocks, width 768,  levels [2, 5, 8, 11],  ~86M weights
                  weights https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt (key "ema_encoder")

Checked against facebookresearch/vjepa2 at commit 204698b45b3712590f06245fbfba32d3be539812:
  * builder      src/hub/backbones.py :: vjepa2_1_vit_large_384
  * weights      https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt   (key "ema_encoder")
  * one image    is fed as [B, 3, 1, H, W]; the encoder then uses its image patch embedding
  * features     encoder.out_layers = [5, 11, 17, 23] returns those four blocks' tokens, each layer-normed
  * 384 x 384 input -> 24 x 24 = 576 tokens of size 1024 per level

The hub function in that commit downloads from http://localhost:8300, which does not work, so the
checkpoint is downloaded from the public URL above and loaded by hand (same keys, strict).
"""
from __future__ import annotations

import os
import sys
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora import add_lora

CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitl_dist_vitG_384.pt"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class VJEPA21Backbone(nn.Module):
    """
    images [B,3,H,W] in [0,1]  ->  list of 4 token maps [B, (H/16)*(W/16), 1024]

    lora_rank = 0 : every encoder weight is frozen and the encoder runs under torch.no_grad().
    lora_rank > 0 : LoRA on the query/value projections of the last `lora_blocks` blocks is the only
                    trainable part; all original weights stay frozen.
    """

    def __init__(self, repo_dir: str, checkpoint: str | None, lora_rank: int = 0, lora_blocks: int = 8,
                 lora_alpha: float | None = None, chunk: int = 16, amp: str = "none", encoder: str = "vitl"):
        super().__init__()
        repo_dir = os.path.abspath(os.path.expanduser(repo_dir))
        if not os.path.exists(os.path.join(repo_dir, "src", "hub", "backbones.py")):
            raise FileNotFoundError(f"{repo_dir} is not a clone of facebookresearch/vjepa2")
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from src.hub import backbones as vj                                # noqa: E402

        build = {"vitl": vj.vjepa2_1_vit_large_384, "vitb": vj.vjepa2_1_vit_base_384}[encoder]
        encoder_name = encoder
        encoder, _predictor = build(pretrained=False)
        del _predictor
        if checkpoint is not None:
            path = os.path.expanduser(checkpoint)
            try:
                state = torch.load(path, map_location="cpu", weights_only=True)
            except Exception:                                              # the file also holds optimiser state
                state = torch.load(path, map_location="cpu", weights_only=False)
            encoder.load_state_dict(vj._clean_backbone_key(state["ema_encoder"]), strict=True)
            del state
        self.encoder, self.encoder_name = encoder, encoder_name
        self.n_params = sum(p.numel() for p in encoder.parameters())
        self.embed_dim, self.patch_size = encoder.embed_dim, 16
        self.levels = list(encoder.hierarchical_layers)                    # [5, 11, 17, 23] for ViT-L
        self.encoder.out_layers = self.levels
        for p in self.encoder.parameters():
            p.requires_grad_(False)
        self.lora_rank = lora_rank
        self.lora_block_ids = add_lora(self.encoder, lora_rank, lora_blocks, lora_alpha) if lora_rank > 0 else []
        self.chunk = chunk
        # amp: run the encoder in bfloat16/float16 to save time and memory; its outputs are returned in float32.
        # The same setting must be used for every model that is compared.
        self.amp = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[amp]
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.encoder.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()                                                # the encoder never leaves eval mode
        return self

    def _encode(self, x: torch.Tensor) -> List[torch.Tensor]:
        if self.amp is not None and x.is_cuda:
            with torch.autocast("cuda", dtype=self.amp):
                return [o.float() for o in self.encoder(x.unsqueeze(2))]
        return self.encoder(x.unsqueeze(2))                                # [B,3,1,H,W] -> image mode

    def forward(self, images: torch.Tensor) -> Tuple[List[torch.Tensor], Tuple[int, int]]:
        B, _, H, W = images.shape
        assert H % self.patch_size == 0 and W % self.patch_size == 0, "image size must be a multiple of 16"
        x = (images - self.mean) / self.std
        outs: List[List[torch.Tensor]] = []
        for s in range(0, B, self.chunk):
            if self.lora_rank > 0:
                outs.append(self._encode(x[s:s + self.chunk]))
            else:
                with torch.no_grad():
                    outs.append(self._encode(x[s:s + self.chunk]))
        levels = [torch.cat([o[i] for o in outs], dim=0) for i in range(len(self.levels))]
        return levels, (H // self.patch_size, W // self.patch_size)


class DummyBackbone(nn.Module):
    """A tiny random stand-in with the same interface. For tests on a CPU only; never for results."""

    def __init__(self, embed_dim: int = 64, lora_rank: int = 0):
        super().__init__()
        self.embed_dim, self.patch_size, self.lora_rank = embed_dim, 16, lora_rank
        self.levels = [0, 1, 2, 3]
        self.stem = nn.Conv2d(3, embed_dim, 16, 16)
        self.mix = nn.ModuleList(nn.Conv2d(embed_dim, embed_dim, 3, 1, 1) for _ in range(4))
        for p in self.parameters():
            p.requires_grad_(False)

    def forward(self, images: torch.Tensor):
        with torch.no_grad():
            x = self.stem(images - 0.5)
            outs = []
            for m in self.mix:
                x = x + torch.tanh(m(x))
                outs.append(F.layer_norm(x.flatten(2).transpose(1, 2), (self.embed_dim,)))
        return outs, (images.shape[2] // 16, images.shape[3] // 16)
