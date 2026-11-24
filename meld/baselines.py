import torch
from torch import nn


def world_rays(poses, intrinsics, size):
    v, u = torch.meshgrid(torch.arange(size, dtype=torch.float32), torch.arange(size, dtype=torch.float32), indexing="ij")
    pixels = torch.stack([u, v, torch.ones_like(u)], -1).to(poses.device)
    rays = pixels @ torch.linalg.inv(intrinsics).transpose(-1, -2)[:, None]
    return rays @ poses[:, None, :3, :3].transpose(-1, -2)


class FlatGround(nn.Module):

    def __init__(self, height, image_size=384, max_depth=30.0):
        super().__init__()
        self.height, self.image_size, self.max_depth = float(height), image_size, max_depth

    def forward(self, features=None, poses=None, intrinsics=None, rgb=None):
        down = -world_rays(poses[:, -1], intrinsics[:, -1], self.image_size)[..., 2]
        depth = torch.where(down > 1e-6, self.height / down.clamp_min(1e-6), torch.full_like(down, self.max_depth))
        return depth.clamp(0.01, self.max_depth)


class MeanDepth(nn.Module):

    def __init__(self, depth_map):
        super().__init__()
        self.register_buffer("depth_map", depth_map)

    def forward(self, features=None, poses=None, intrinsics=None, rgb=None):
        return self.depth_map.expand(len(features), -1, -1)


@torch.no_grad()
def fit(loader, image_size, max_batches=None):
    heights, log_sum, count = [], torch.zeros(image_size, image_size), torch.zeros(image_size, image_size)
    for number, batch in enumerate(loader):
        if max_batches is not None and number >= max_batches:
            break
        depth, valid = batch["depth"], batch["valid"]
        down = -world_rays(batch["poses"][:, -1], batch["intrinsics"][:, -1], image_size)[..., 2]
        below = (depth * down)[valid]
        heights.append(below[torch.randperm(len(below))[:20000]])
        log_sum += torch.where(valid, depth.clamp_min(1e-3).log(), 0.0).sum(0)
        count += valid.sum(0)
    height = torch.cat(heights).median().item()
    seen = count > 0
    log_mean = torch.where(seen, log_sum / count.clamp_min(1), (log_sum.sum() / count.sum()))
    return height, log_mean.exp()
