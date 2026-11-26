import torch
from torch import nn

from meld.geometry import reproject_depth
from .base import DepthHead


class HistorySwap(nn.Module):
    """No training: Base depth, with dark current pixels replaced by Base depth reprojected from lit history pixels."""

    def __init__(self, channels=768, width=256, image_size=384, lit_threshold=0.1):
        super().__init__()
        self.head = DepthHead(channels, width, image_size)
        self.lit_threshold = lit_threshold

    @torch.no_grad()
    def forward(self, features, poses=None, intrinsics=None, rgb=None):
        batch, length = features.shape[:2]
        predicted = self.head(features.flatten(0, 1)).reshape(batch, length, self.head.image_size, self.head.image_size)
        current = predicted[:, -1]
        if length < 2:
            return current
        brightness = rgb.mean(dim=2)
        output = current.clone()
        for b in range(batch):
            reprojected = reproject_depth(
                predicted[b, :-1], brightness[b, :-1] >= self.lit_threshold,
                poses[b, :-1], intrinsics[b, :-1], poses[b, -1], intrinsics[b, -1],
            )
            latest = torch.full_like(current[b], float("inf"))
            for frame in reprojected:
                hit = torch.isfinite(frame)
                latest[hit] = frame[hit]
            swap = torch.isfinite(latest) & (brightness[b, -1] < self.lit_threshold)
            output[b] = torch.where(swap, latest, current[b])
        return output
