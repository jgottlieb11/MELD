"""
Photometric augmentation: make rendered frames look like frames from a real camera at a wrong exposure.

Applied to the INPUT IMAGE ONLY (labels never change) and in the same way for every model that is
trained (baseline and all memories), so no method gets an advantage from it.

Steps, on linear light (sRGB gamma removed):
  1. exposure gain   one random gain per clip plus a small per-frame change. POLAR Traverse recorded each
                     scene at 15 exposure times because "the appropriate exposure level changes as the
                     cameras move" (Hansen et al., 2024); our own test showed frozen V-JEPA 2.1 features
                     degrade as frames get darker.
  2. sensor noise    shot + read noise, variance = read + shot * signal, with the parameter ranges of
                     Brooks et al., "Unprocessing Images for Learned Raw Denoising" (CVPR 2019):
                     log(shot) ~ U(log 1e-4, log 0.012),  log(read) ~ N(2.18 log(shot) + 1.2, 0.26)
  3. clipping to [0,1] (saturation and black crush), gamma, 8-bit rounding
  4. grayscale with probability p_gray (POLAR cameras are monochrome)
"""
from __future__ import annotations

import math

import torch


class PhotometricAugment:
    def __init__(self, gain_log2=(-4.0, 2.0), frame_jitter_log2: float = 0.3, noise: bool = True,
                 p_gray: float = 0.5, gamma: float = 2.2):
        self.gain_log2, self.jitter, self.noise, self.p_gray, self.gamma = gain_log2, frame_jitter_log2, noise, p_gray, gamma

    def __call__(self, clip: torch.Tensor, g: torch.Generator) -> torch.Tensor:
        """clip [T,3,H,W] in [0,1] -> same shape."""
        T = clip.shape[0]
        u = lambda *shape: torch.rand(*shape, generator=g)
        n = lambda *shape: torch.randn(*shape, generator=g)
        lin = clip.clamp(0, 1) ** self.gamma
        gain = self.gain_log2[0] + (self.gain_log2[1] - self.gain_log2[0]) * u(1) + self.jitter * n(T)
        lin = lin * (2.0 ** gain).view(T, 1, 1, 1)
        if self.noise:
            log_shot = math.log(1e-4) + (math.log(0.012) - math.log(1e-4)) * u(1)
            log_read = 2.18 * log_shot + 1.2 + 0.26 * n(1)
            var = torch.exp(log_read) + torch.exp(log_shot) * lin.clamp(min=0)
            lin = lin + torch.sqrt(var) * n(*lin.shape)
        out = lin.clamp(0, 1) ** (1.0 / self.gamma)
        if u(1).item() < self.p_gray:
            w = out.new_tensor([0.2126, 0.7152, 0.0722]).view(1, 3, 1, 1)
            out = (out * w).sum(1, keepdim=True).expand(-1, 3, -1, -1)
        return torch.round(out * 255.0) / 255.0
