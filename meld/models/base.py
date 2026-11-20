import torch
from torch import nn
from torch.nn import functional as F


class DepthHead(nn.Module):
    def __init__(self, channels=768, width=256, image_size=384):
        super().__init__()
        self.image_size = image_size
        self.net = nn.Sequential(
            nn.Conv2d(channels, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, width // 2, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width // 2, 1, 1),
        )

    def forward(self, tokens):
        batch, count, channels = tokens.shape
        side = int(count**0.5)
        if side * side != count:
            raise ValueError("Expected a square feature grid")
        x = tokens.transpose(1, 2).reshape(batch, channels, side, side)
        x = self.net(x)
        x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return F.softplus(x[:, 0]) + 1e-3


class Base(nn.Module):
    def __init__(self, channels=768, width=256, image_size=384):
        super().__init__()
        self.head = DepthHead(channels, width, image_size)

    def forward(self, features, **kwargs):
        return self.head(features[:, -1])
