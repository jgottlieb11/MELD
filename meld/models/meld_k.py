import math

import torch
from torch import nn
from torch.nn import functional as F

from .base import DepthHead


def patch_brightness(rgb, side):
    batch, frames = rgb.shape[:2]
    brightness = rgb.mean(dim=2).reshape(batch * frames, 1, rgb.shape[-2], rgb.shape[-1])
    return F.adaptive_avg_pool2d(brightness, (side, side)).reshape(batch, frames, side * side)


class MELDK(nn.Module):
    def __init__(self, channels=768, width=256, image_size=384, retrieval_dim=128, top_k=5, lit_only=False,
                 dark_only=False, lit_threshold=0.1):
        super().__init__()
        self.head = DepthHead(channels, width, image_size)
        self.query = nn.Linear(channels, retrieval_dim)
        self.key = nn.Linear(channels, retrieval_dim)
        self.value = nn.Linear(channels, retrieval_dim)
        self.project = nn.Linear(retrieval_dim, channels)
        self.gate = nn.Linear(2 * channels, channels)
        self.log_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.top_k = top_k
        self.lit_only = lit_only
        self.dark_only = dark_only
        self.lit_threshold = lit_threshold
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    def retrieve(self, features, rgb=None):
        current = features[:, -1]
        past = features[:, :-1].flatten(1, 2)
        q = F.normalize(self.query(current), dim=-1)
        k = F.normalize(self.key(past), dim=-1)
        scores = torch.bmm(q, k.transpose(1, 2)) * self.log_scale.exp()
        if self.lit_only:
            side = int(current.shape[1] ** 0.5)
            lit = patch_brightness(rgb[:, :-1], side).flatten(1) >= self.lit_threshold
            scores = scores.masked_fill(~lit[:, None], -1e4)
        selected, indices = scores.topk(min(self.top_k, scores.shape[-1]), dim=-1)
        values = self.value(past)
        batch = torch.arange(features.shape[0], device=features.device)[:, None, None]
        weights = selected.softmax(dim=-1)
        if self.lit_only:
            weights = weights * (selected > -1e3)
        retrieved = (values[batch, indices] * weights.unsqueeze(-1)).sum(dim=2)
        return self.project(retrieved), indices

    def forward(self, features, rgb=None, **kwargs):
        current = features[:, -1]
        if features.shape[1] < 2:
            return self.head(current)
        if (self.lit_only or self.dark_only) and rgb is None:
            raise ValueError("lit_only and dark_only need the RGB frames")
        retrieved, _ = self.retrieve(features, rgb)
        gate = torch.sigmoid(self.gate(torch.cat([current, retrieved], dim=-1)))
        prediction = self.head(current + gate * retrieved)
        if not self.dark_only:
            return prediction
        dark = rgb[:, -1].mean(dim=1) < self.lit_threshold
        with torch.no_grad():
            base = self.head(current)
        return torch.where(dark, prediction, base)
