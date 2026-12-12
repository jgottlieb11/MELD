import torch


def backward_matches(history_depth, history_valid, history_lit, poses, intrinsics, depth, tolerance=0.05):
    frames, height, width = history_depth.shape
    device, dtype = depth.device, depth.dtype
    v, u = torch.meshgrid(torch.arange(height, device=device, dtype=dtype),
                          torch.arange(width, device=device, dtype=dtype), indexing="ij")
    pixels = torch.stack([u.flatten(), v.flatten(), torch.ones_like(u).flatten()])
    points = (torch.linalg.inv(intrinsics[-1]) @ pixels) * depth.reshape(1, -1)
    relative = torch.linalg.inv(poses[:-1]) @ poses[-1]
    moved = relative[:, :3, :3] @ points + relative[:, :3, 3:4]
    z = moved[:, 2]
    projected = intrinsics[:-1] @ moved
    pu = torch.round(projected[:, 0] / z.clamp_min(1e-6)).long()
    pv = torch.round(projected[:, 1] / z.clamp_min(1e-6)).long()
    inside = (z > 0.01) & (pu >= 0) & (pu < width) & (pv >= 0) & (pv < height)
    index = (pv.clamp(0, height - 1) * width + pu.clamp(0, width - 1))
    sample = lambda maps: torch.gather(maps.reshape(frames, -1), 1, index)
    lit = inside & sample(history_valid) & sample(history_lit)
    agree = (sample(history_depth) - z).abs() <= tolerance * z.clamp_min(1e-3)
    return lit.reshape(frames, height, width), agree.reshape(frames, height, width)


def visibility_labels(history_depth, history_valid, history_shadow, poses, intrinsics, depth, valid, shadow, tolerance=0.05):
    """Split current shadow pixels by whether the same surface point was seen lit in a history frame.

    Uses true depth, poses and shadow masks, so labels are for evaluation only. Each current pixel is lifted to 3D
    with its true depth and projected into every history frame (backward warp, so no splatting holes). It is `seen`
    when it lands on a valid, lit history pixel whose true depth matches the point's depth in that camera within
    `tolerance` (relative), which rejects points hidden behind other terrain.
    Returns (seen, occluded): occluded = it lands on a lit history pixel, but at a different depth.
    """
    lit, agree = backward_matches(history_depth, history_valid, ~history_shadow, poses, intrinsics, depth, tolerance)
    target = valid & shadow
    seen = target & (lit & agree).any(dim=0)
    occluded = target & lit.any(dim=0) & ~seen
    return seen, occluded
