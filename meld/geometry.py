import torch


def project_memory(features, depths, poses, intrinsics, target_pose, target_intrinsics, observed, image_size):
    batch_size, history, count, channels = features.shape
    side = int(count**0.5)
    if side * side != count:
        raise ValueError("Expected a square feature grid")

    device = features.device
    dtype = depths.dtype
    stride = image_size / side
    centres = (torch.arange(side, device=device, dtype=dtype) + 0.5) * stride - 0.5
    yy, xx = torch.meshgrid(centres, centres, indexing="ij")
    pixels = torch.stack([xx.flatten(), yy.flatten(), torch.ones(count, device=device, dtype=dtype)])
    total = batch_size * history

    src_k = intrinsics.reshape(total, 3, 3)
    dst_k = target_intrinsics[:, None].expand(-1, history, -1, -1).reshape(total, 3, 3)

    rays = torch.bmm(torch.linalg.inv(src_k), pixels.unsqueeze(0).expand(total, -1, -1))
    points_camera = rays * depths.reshape(total, 1, count)
    src_pose = poses.reshape(total, 4, 4)
    dst_pose = target_pose[:, None].expand(-1, history, -1, -1).reshape(total, 4, 4)
    points_world = torch.bmm(src_pose[:, :3, :3], points_camera) + src_pose[:, :3, 3:4]
    dst_inverse = torch.linalg.inv(dst_pose)
    projected_camera = torch.bmm(dst_inverse[:, :3, :3], points_world) + dst_inverse[:, :3, 3:4]
    z = projected_camera[:, 2]
    projected = torch.bmm(dst_k, projected_camera)
    u = torch.floor((projected[:, 0] / z.clamp_min(1e-6) + 0.5) / stride).long()
    v = torch.floor((projected[:, 1] / z.clamp_min(1e-6) + 0.5) / stride).long()

    valid = (
        (z > 0.01)
        & torch.isfinite(z)
        & (u >= 0)
        & (u < side)
        & (v >= 0)
        & (v < side)
        & observed.reshape(total, count)
    )
    indices = (v * side + u).clamp(0, count - 1).reshape(batch_size, history * count)
    z = z.reshape(batch_size, history * count)
    valid = valid.reshape(batch_size, history * count)
    flat_features = features.reshape(batch_size, history * count, channels)

    output = features.new_zeros(batch_size, count, channels)
    confidence = features.new_zeros(batch_size, count, 1)

    for b in range(batch_size):
        if not valid[b].any():
            continue
        targets = indices[b, valid[b]]
        distances = z[b, valid[b]]
        source_indices = torch.arange(history * count, device=device)[valid[b]]
        z_buffer = torch.full((count,), float("inf"), device=device, dtype=dtype)
        z_buffer.scatter_reduce_(0, targets, distances, reduce="amin", include_self=True)
        nearest = (distances - z_buffer[targets]).abs() < 1e-4
        chosen = torch.full((count,), -1, device=device, dtype=torch.long)
        chosen.scatter_reduce_(0, targets[nearest], source_indices[nearest], reduce="amax", include_self=True)
        occupied = chosen >= 0
        output[b, occupied] = flat_features[b, chosen[occupied]]
        confidence[b, occupied] = 1

    return output, confidence


def reproject_depth(depths, keep, poses, intrinsics, target_pose, target_intrinsics):
    frames, height, width = depths.shape
    device, dtype = depths.device, depths.dtype
    v, u = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype), torch.arange(width, device=device, dtype=dtype), indexing="ij"
    )
    pixels = torch.stack([u.flatten(), v.flatten(), torch.ones_like(u).flatten()])
    rays = torch.linalg.inv(intrinsics) @ pixels
    points = rays * depths.reshape(frames, 1, -1)
    relative = torch.linalg.inv(target_pose) @ poses
    moved = relative[:, :3, :3] @ points + relative[:, :3, 3:4]
    z = moved[:, 2]
    projected = target_intrinsics @ moved
    pu = torch.round(projected[:, 0] / z.clamp_min(1e-6)).long()
    pv = torch.round(projected[:, 1] / z.clamp_min(1e-6)).long()
    inside = (
        keep.reshape(frames, -1)
        & torch.isfinite(z)
        & (z > 0.01)
        & (pu >= 0)
        & (pu < width)
        & (pv >= 0)
        & (pv < height)
    )
    frame = torch.arange(frames, device=device)[:, None].expand_as(pu)
    index = (frame * height * width + pv * width + pu)[inside]
    output = torch.full((frames * height * width,), float("inf"), device=device, dtype=dtype)
    output.scatter_reduce_(0, index, z[inside], reduce="amin", include_self=True)
    return output.reshape(frames, height, width)
