import torch
from torch import nn

from meld.geometry import reproject_depth
from .base import DepthHead


@torch.no_grad()
def reprojected_history(depths, brightness, poses, intrinsics, lit_threshold):
    output = torch.full_like(depths[:, -1], float("inf"))
    for b in range(depths.shape[0]):
        frames = reproject_depth(
            depths[b, :-1], brightness[b, :-1] >= lit_threshold,
            poses[b, :-1], intrinsics[b, :-1], poses[b, -1], intrinsics[b, -1],
        )
        for frame in frames:
            hit = torch.isfinite(frame)
            output[b][hit] = frame[hit]
    return output


class HistorySwap(nn.Module):
    def __init__(self, channels=768, width=256, image_size=384, lit_threshold=0.1):
        super().__init__()
        self.head = DepthHead(channels, width, image_size)
        self.lit_threshold = lit_threshold

    @torch.no_grad()
    def forward(self, features, poses=None, intrinsics=None, rgb=None, history_depth=None, history_valid=None):
        batch, length = features.shape[:2]
        predicted = self.head(features.flatten(0, 1)).reshape(batch, length, self.head.image_size, self.head.image_size)
        current = predicted[:, -1]
        if length < 2:
            return current
        brightness = rgb.mean(dim=2)
        if history_depth is not None:
            predicted = torch.cat([history_depth, current.unsqueeze(1)], dim=1)
            brightness = torch.cat([brightness[:, :-1] * history_valid, brightness[:, -1:]], dim=1)
        latest = reprojected_history(predicted, brightness, poses, intrinsics, self.lit_threshold)
        swap = torch.isfinite(latest) & (brightness[:, -1] < self.lit_threshold)
        return torch.where(swap, latest, current)
