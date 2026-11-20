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

    def forward(self, features, poses=None, intrinsics=None, rgb=None):
        if poses is None or intrinsics is None or rgb is None:
            raise ValueError("MELD-G requires camera poses, intrinsics and RGB frames")

        current = features[:, -1]
        if features.shape[1] < 2:
            return self.head(current)

        batch, length, count, channels = features.shape
        side = int(count**0.5)

        with torch.no_grad():
            past = features[:, :-1].reshape(batch * (length - 1), count, channels)
            predicted = self.head(past)
            depth_grid = F.adaptive_avg_pool2d(predicted.unsqueeze(1), (side, side))
            depth_grid = depth_grid.reshape(batch, length - 1, count)
            brightness = rgb[:, :-1].mean(dim=2).reshape(batch * (length - 1), 1, rgb.shape[-2], rgb.shape[-1])
            brightness = F.adaptive_avg_pool2d(brightness, (side, side))
            observed = (brightness.reshape(batch, length - 1, count) >= self.lit_threshold)
            historical, confidence = project_memory(
                features[:, :-1].detach(),
                depth_grid.float(),
                poses[:, :-1],
                intrinsics[:, :-1],
                poses[:, -1],
                intrinsics[:, -1],
                observed,
                self.head.image_size,
            )

        historical = self.project(historical)
        gate = torch.sigmoid(self.gate(torch.cat([current, historical, confidence], dim=-1)))
        return self.head(current + gate * historical)
