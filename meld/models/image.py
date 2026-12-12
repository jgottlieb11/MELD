import torch
from torch import nn
from torch.nn import functional as F

from meld.features import preprocess
from .swap import reprojected_history


def block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.GELU(),
        nn.Conv2d(outputs, outputs, 3, padding=1, bias=False), nn.BatchNorm2d(outputs), nn.GELU(),
    )


class Decoder(nn.Module):
    def __init__(self, skips, width):
        super().__init__()
        deepest, *rest = skips[::-1]
        self.stages = nn.ModuleList()
        current = deepest
        for skip in rest:
            self.stages.append(block(current + skip, width))
            current = width
            width = max(width // 2, 32)
        self.out = nn.Conv2d(current, 1, 1)

    def forward(self, maps):
        x, *rest = maps[::-1]
        for stage, skip in zip(self.stages, rest):
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = stage(torch.cat([x, skip], dim=1))
        return self.out(x)


class UNetEncoder(nn.Module):
    def __init__(self, widths=(32, 64, 128, 256, 512)):
        super().__init__()
        self.stages = nn.ModuleList()
        previous = 3
        for width in widths:
            self.stages.append(block(previous, width))
            previous = width
        self.widths = widths

    def forward(self, x):
        maps = []
        for number, stage in enumerate(self.stages):
            if number:
                x = F.max_pool2d(x, 2)
            x = stage(x)
            maps.append(x)
        return maps


class ResNetEncoder(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        from torchvision.models import ResNet50_Weights, resnet50

        net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.layers = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.widths = (64, 256, 512, 1024, 2048)

    def forward(self, x):
        x = self.stem(x)
        maps = [x]
        x = self.pool(x)
        for layer in self.layers:
            x = layer(x)
            maps.append(x)
        return maps


class ImageDepth(nn.Module):
    def __init__(self, encoder="unet", image_size=384):
        super().__init__()
        self.encoder = UNetEncoder() if encoder == "unet" else ResNetEncoder()
        self.decoder = Decoder(self.encoder.widths, 256)
        self.image_size = image_size

    def depth(self, rgb):
        x = self.decoder(self.encoder(preprocess(rgb)))
        x = F.interpolate(x, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False)
        return F.softplus(x[:, 0]) + 1e-3

    def forward(self, features=None, rgb=None, **kwargs):
        return self.depth(rgb[:, -1])


class ImageSwap(ImageDepth):
    def __init__(self, encoder="unet", image_size=384, lit_threshold=0.1):
        super().__init__(encoder, image_size)
        self.lit_threshold = lit_threshold

    @torch.no_grad()
    def forward(self, features=None, poses=None, intrinsics=None, rgb=None, **kwargs):
        batch, length = rgb.shape[:2]
        predicted = torch.stack([self.depth(rgb[:, i]) for i in range(length)], dim=1)
        current = predicted[:, -1]
        if length < 2:
            return current
        brightness = rgb.mean(dim=2)
        latest = reprojected_history(predicted, brightness, poses, intrinsics, self.lit_threshold)
        swap = torch.isfinite(latest) & (brightness[:, -1] < self.lit_threshold)
        return torch.where(swap, latest, current)
