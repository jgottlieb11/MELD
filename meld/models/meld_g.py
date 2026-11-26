import torch
from torch import nn
from torch.nn import functional as F

from meld.geometry import project_memory
from .base import DepthHead


class MELDG(nn.Module):
    def __init__(self, channels=768, width=256, image_size=384, lit_threshold=0.1):
        super().__init__()
        self.head = DepthHead(channels, width, image_size)
        self.project = nn.Linear(channels, channels)
        self.gate = nn.Linear(2 * channels + 1, channels)
        self.lit_threshold = lit_threshold
        nn.init.zeros_(self.project.weight)
        nn.init.zeros_(self.project.bias)

    @torch.no_grad()
    def memory(self, features, poses, intrinsics, rgb):
        batch, length, count, channels = features.shape
        side = int(count**0.5)
        history = length - 1
        past = features[:, :-1].reshape(batch * history, count, channels)
        predicted = self.head(past)
        depth = F.adaptive_avg_pool2d(predicted.unsqueeze(1), (side, side)).reshape(batch, history, count)
        brightness = rgb[:, :-1].mean(dim=2).reshape(batch * history, 1, rgb.shape[-2], rgb.shape[-1])
        brightness = F.adaptive_avg_pool2d(brightness, (side, side)).reshape(batch, history, count)
        observed = brightness >= self.lit_threshold
        return project_memory(
            features[:, :-1],
            depth.float(),
            poses[:, :-1],
            intrinsics[:, :-1],
            poses[:, -1],
            intrinsics[:, -1],
            observed,
            self.head.image_size,
        )

    def forward(self, features, poses=None, intrinsics=None, rgb=None):
        current = features[:, -1]
        if features.shape[1] < 2:
            return self.head(current)
        if poses is None or intrinsics is None or rgb is None:
            raise ValueError("MELD-G requires camera poses, intrinsics and RGB frames")
        historical, confidence = self.memory(features, poses, intrinsics, rgb)
        historical = self.project(historical) * confidence
        gate = torch.sigmoid(self.gate(torch.cat([current, historical, confidence], dim=-1)))
        return self.head(current + gate * historical)
