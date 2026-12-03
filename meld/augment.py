import math
import random

import torch


def darken(rgb, shadow, rng, p_dark=0.5, p_blackout=0.5, dark=(0.15, 0.6), blackout=(0.0, 0.1)):
    rgb, shadow = rgb.clone(), shadow.clone()
    batch, _, height, width = rgb.shape
    y, x = torch.meshgrid(torch.linspace(-1, 1, height, device=rgb.device),
                          torch.linspace(-1, 1, width, device=rgb.device), indexing="ij")
    changed = torch.zeros(batch, dtype=torch.bool)
    for b in range(batch):
        if rng.random() < p_dark:
            rgb[b] *= rng.uniform(*dark)
            changed[b] = True
        if rng.random() < p_blackout:
            angle = rng.uniform(0, 2 * math.pi)
            mask = x * math.cos(angle) + y * math.sin(angle) > rng.uniform(-0.5, 0.5)
            rgb[b][:, mask] *= rng.uniform(*blackout)
            shadow[b] |= mask
            changed[b] = True
    return rgb, shadow, changed


def generator(seed):
    return random.Random(seed)
