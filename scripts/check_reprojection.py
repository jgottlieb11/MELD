import argparse
import json
from pathlib import Path

import numpy as np

from meld.data import load_depth


def depth_metres(entry, max_depth):
    raw = load_depth(entry["depth"]).astype(np.float64)
    depth = raw * entry.get("depth_scale", 1.0)
    valid = np.isfinite(depth) & (depth > 0.01) & (depth <= max_depth)
    if "invalid_depth_value" in entry:
        valid &= raw != entry["invalid_depth_value"]
    return depth, valid


def camera_matrix(entry, width, height):
    matrix = np.asarray(entry["intrinsics"], dtype=np.float64).copy()
    source_width, source_height = entry.get("intrinsics_resolution", [width, height])
    sx, sy = width / source_width, height / source_height
    matrix[0] *= sx
    matrix[1] *= sy
    matrix[0, 2] += 0.5 * sx - 0.5
    matrix[1, 2] += 0.5 * sy - 0.5
    return matrix


def pair_errors(source, target, max_depth, ray_depth, stride):
    depth, valid = depth_metres(source, max_depth)
    target_depth, target_valid = depth_metres(target, max_depth)
    height, width = depth.shape
    k_source, k_target = camera_matrix(source, width, height), camera_matrix(target, *target_depth.shape[::-1])

    v, u = np.mgrid[0:height:stride, 0:width:stride]
    keep = valid[v, u]
    pixels = np.stack([u[keep], v[keep], np.ones(keep.sum())]).astype(np.float64)
    rays = np.linalg.inv(k_source) @ pixels
    values = depth[v, u][keep]
    if ray_depth:
        values = values / np.linalg.norm(rays, axis=0)
    points = rays * values

    relative = np.linalg.inv(np.asarray(target["pose"])) @ np.asarray(source["pose"])
    moved = relative[:3, :3] @ points + relative[:3, 3:4]
    z = moved[2]
    projected = k_target @ moved
    pu = np.round(projected[0] / np.maximum(z, 1e-9)).astype(int)
    pv = np.round(projected[1] / np.maximum(z, 1e-9)).astype(int)
    inside = (z > 0.01) & (pu >= 0) & (pu < target_depth.shape[1]) & (pv >= 0) & (pv < target_depth.shape[0])
    pu, pv, z, rays_moved = pu[inside], pv[inside], z[inside], moved[:, inside]
    observed = target_valid[pv, pu]
    pu, pv, z, rays_moved = pu[observed], pv[observed], z[observed], rays_moved[:, observed]
    reference = target_depth[pv, pu]
    if ray_depth:
        predicted = np.linalg.norm(rays_moved, axis=0)
    else:
        predicted = z
    return np.abs(predicted - reference) / reference, inside.mean() if inside.size else 0.0


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--offset", type=int, default=1, help="frames between source and target")
    parser.add_argument("--pairs", type=int, default=20)
    parser.add_argument("--stride", type=int, default=8, help="pixel subsampling")
    parser.add_argument("--max-depth", type=float, default=50.0)
    args = parser.parse_args(argv)

    sequences = {}
    for line in args.manifest.open():
        if line.strip():
            entry = json.loads(line)
            sequences.setdefault(entry["sequence_id"], {})[entry["frame_index"]] = entry
    pairs = [(items[i], items[i + args.offset]) for items in sequences.values() for i in sorted(items)
             if i + args.offset in items]
    if not pairs:
        raise SystemExit("no frame pairs at this offset")
    chosen = [pairs[i] for i in np.linspace(0, len(pairs) - 1, min(args.pairs, len(pairs))).astype(int)]

    results = {}
    for name, ray_depth in (("z-depth", False), ("ray-length depth", True)):
        errors = [pair_errors(a, b, args.max_depth, ray_depth, args.stride)[0] for a, b in chosen]
        errors = np.concatenate(errors)
        results[name] = errors
        print(f"{name:>17}: {errors.size} points, median rel. error {np.median(errors):.4f}, "
              f"within 5% {np.mean(errors < 0.05):.1%}")
    return results


if __name__ == "__main__":
    main()
