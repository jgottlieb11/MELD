import torch
from torch import nn
from torch.nn import functional as F

from meld.geometry import project_memory
from .base import DepthHead
from .swap import reprojected_history

FUSIONS = ("gate", "add", "gate_no_confidence")
FUSION_INPUTS = ("depth_g", "depth_s", "hit", "brightness")


class MELDG(nn.Module):
    def __init__(self, channels=768, width=256, image_size=384, lit_threshold=0.1, dark_only=False, fusion="gate",
                 zero_init=True):
        super().__init__()
        if fusion not in FUSIONS:
            raise ValueError(f"unknown fusion {fusion!r}")
        self.head = DepthHead(channels, width, image_size)
        self.project = nn.Linear(channels, channels)
        if fusion != "add":
            self.gate = nn.Linear(2 * channels + (fusion == "gate"), channels)
        self.fusion = fusion
        self.lit_threshold = lit_threshold
        self.dark_only = dark_only
        if zero_init:
            nn.init.zeros_(self.project.weight)
            nn.init.zeros_(self.project.bias)

    @torch.no_grad()
    def past_depth(self, features, history_depth=None, history_valid=None):
        batch, length = features.shape[:2]
        size = self.head.image_size
        past = self.head(features[:, :-1].flatten(0, 1)).reshape(batch, length - 1, size, size)
        if history_depth is not None:
            past = torch.where(history_valid > 0, history_depth, past)
        return past

    @torch.no_grad()
    def memory(self, features, poses, intrinsics, rgb, past):
        batch, length, count, channels = features.shape
        side = int(count**0.5)
        history = length - 1
        depth = F.adaptive_avg_pool2d(past.flatten(0, 1).unsqueeze(1), (side, side)).reshape(batch, history, count)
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

    def remembered(self, features, poses, intrinsics, rgb, past):
        current = features[:, -1]
        historical, confidence = self.memory(features, poses, intrinsics, rgb, past)
        historical = self.project(historical) * confidence
        if self.fusion == "add":
            return self.head(current + historical)
        inputs = [current, historical] + ([confidence] if self.fusion == "gate" else [])
        gate = torch.sigmoid(self.gate(torch.cat(inputs, dim=-1)))
        return self.head(current + gate * historical)

    def keep_lit(self, prediction, features, rgb):
        if not self.dark_only:
            return prediction
        dark = rgb[:, -1].mean(dim=1) < self.lit_threshold
        with torch.no_grad():
            base = self.head(features[:, -1])
        return torch.where(dark, prediction, base)

    def check(self, poses, intrinsics, rgb):
        if poses is None or intrinsics is None or rgb is None:
            raise ValueError("MELD-G requires camera poses, intrinsics and RGB frames")

    def forward(self, features, poses=None, intrinsics=None, rgb=None, history_depth=None, history_valid=None):
        if features.shape[1] < 2:
            return self.head(features[:, -1])
        self.check(poses, intrinsics, rgb)
        past = self.past_depth(features, history_depth, history_valid)
        return self.keep_lit(self.remembered(features, poses, intrinsics, rgb, past), features, rgb)


class MELDGD(MELDG):
    def __init__(self, channels=768, width=256, image_size=384, lit_threshold=0.1, dark_only=True, fusion_width=16,
                 fusion_layers=2, fusion_bias=-5.0, fusion_inputs=FUSION_INPUTS, **options):
        super().__init__(channels, width, image_size, lit_threshold, dark_only, **options)
        unknown = set(fusion_inputs) - set(FUSION_INPUTS)
        if unknown:
            raise ValueError(f"unknown fusion inputs {sorted(unknown)}")
        layers, size = [], len(FUSION_INPUTS)
        for _ in range(fusion_layers):
            layers += [nn.Conv2d(size, fusion_width, 3, padding=1), nn.GELU()]
            size = fusion_width
        self.fuse = nn.Sequential(*layers, nn.Conv2d(size, 1, 1))
        self.register_buffer("inputs_used", torch.tensor([name in fusion_inputs for name in FUSION_INPUTS]).float(),
                             persistent=False)
        nn.init.zeros_(self.fuse[-1].weight)
        nn.init.constant_(self.fuse[-1].bias, fusion_bias)

    def parts(self, features, poses, intrinsics, rgb, history_depth=None, history_valid=None):
        past = self.past_depth(features, history_depth, history_valid)
        remembered = self.remembered(features, poses, intrinsics, rgb, past)
        brightness = rgb.mean(dim=2)
        with torch.no_grad():
            depths = torch.cat([past, remembered.detach().unsqueeze(1)], dim=1)
            swap = reprojected_history(depths, brightness, poses, intrinsics, self.lit_threshold)
        hit = torch.isfinite(swap)
        swap = torch.where(hit, swap, remembered.detach())
        inputs = torch.stack([remembered.log(), swap.log(), hit.float(), brightness[:, -1]], dim=1)
        inputs = inputs * self.inputs_used[None, :, None, None]
        weight = torch.sigmoid(self.fuse(inputs))[:, 0] * hit
        return remembered, swap, hit, weight

    def forward(self, features, poses=None, intrinsics=None, rgb=None, history_depth=None, history_valid=None):
        if features.shape[1] < 2:
            return self.head(features[:, -1])
        self.check(poses, intrinsics, rgb)
        remembered, swap, hit, weight = self.parts(features, poses, intrinsics, rgb, history_depth, history_valid)
        fused = (1 - weight) * remembered + weight * swap
        return self.keep_lit(fused, features, rgb)


class MELDGSwap(MELDG):
    def forward(self, features, poses=None, intrinsics=None, rgb=None, history_depth=None, history_valid=None):
        if features.shape[1] < 2:
            return self.head(features[:, -1])
        self.check(poses, intrinsics, rgb)
        past = self.past_depth(features, history_depth, history_valid)
        remembered = self.remembered(features, poses, intrinsics, rgb, past)
        with torch.no_grad():
            current = self.head(features[:, -1])
            depths = torch.cat([past, current.unsqueeze(1)], dim=1)
            swap = reprojected_history(depths, rgb.mean(dim=2), poses, intrinsics, self.lit_threshold)
        return self.keep_lit(torch.where(torch.isfinite(swap), swap, remembered), features, rgb)
