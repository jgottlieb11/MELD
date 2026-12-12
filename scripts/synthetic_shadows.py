import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from tqdm import tqdm

from meld.data import SequenceDataset, image_tensor


def box(x, size):
    return F.avg_pool2d(x[None, None], size, stride=1, padding=size // 2, count_include_pad=False)[0, 0]


def ground_axes(points, valid):
    flat = points.flatten(1)[:, valid.flatten()].T
    flat = flat[torch.randperm(len(flat), generator=torch.Generator().manual_seed(0))[:20000]]
    centre = flat.mean(dim=0)
    up = torch.linalg.svd(flat - centre, full_matrices=False).Vh[-1]
    if up @ -centre < 0:
        up = -up
    forward = torch.tensor([0.0, 0.0, 1.0]) - up * up[2]
    forward = forward / forward.norm()
    return up, forward, torch.linalg.cross(up, forward)


def render(depth, valid, intrinsics, azimuth, coverage, generator, edge=0.4):
    height, width = depth.shape
    v, u = torch.meshgrid(torch.arange(height, dtype=torch.float32), torch.arange(width, dtype=torch.float32), indexing="ij")
    rays = torch.linalg.inv(intrinsics) @ torch.stack([u.flatten(), v.flatten(), torch.ones(height * width)])
    points = (rays * depth.flatten()).reshape(3, height, width)
    up, forward, right = ground_axes(points, valid)
    a = math.radians(azimuth)
    toward = math.cos(a) * forward + math.sin(a) * right
    along = torch.linalg.cross(up, toward)
    s = (points * toward[:, None, None]).sum(dim=0)
    q = (points * along[:, None, None]).sum(dim=0)
    phase = 2 * math.pi * torch.rand(3, generator=generator)
    wave = sum(edge / (k + 1) * torch.sin(2 * math.pi * q / length + phase[k]) for k, length in enumerate((2.0, 5.0, 11.0)))
    distance = s + wave
    boundary = torch.quantile(distance[valid][torch.randperm(int(valid.sum()), generator=generator)[:20000]], 1 - coverage)
    return (distance > boundary) & valid


def main():
    parser = argparse.ArgumentParser(description="Darken part of each frame as if a distant ridge blocked the sun, using true depth")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True, help="manifest with synthetic_rgb/_features/_shadow added")
    parser.add_argument("--frames-output", required=True, help="manifest of the darkened frames, for feature extraction")
    parser.add_argument("--coverage", type=float, nargs=2, default=[0.25, 0.5], help="range of the shadowed share of each frame")
    parser.add_argument("--azimuths", type=float, nargs="+", default=[45.0, 135.0, 225.0, 315.0])
    parser.add_argument("--darkness", type=float, default=0.08, help="multiplier on shadowed pixels")
    parser.add_argument("--noise", type=float, default=0.005)
    parser.add_argument("--max-depth", type=float, default=15.0)
    parser.add_argument("--preview", help="PNG with a few frames before and after")
    args = parser.parse_args()

    data = SequenceDataset(args.manifest, 0, 384, max_depth=args.max_depth, current_only=True)
    generator = torch.Generator().manual_seed(0)
    records, frames, stats, shown = [], [], [], []
    entries = [json.loads(line) for line in open(args.manifest) if line.strip()]
    for number, entry in enumerate(tqdm(entries)):
        depth, valid, shadow = data.depth_maps(entry)
        _, intrinsics = data.cameras([entry])
        azimuth = args.azimuths[number % len(args.azimuths)]
        coverage = args.coverage[0] + (args.coverage[1] - args.coverage[0]) * float(torch.rand(1, generator=generator))
        synthetic = render(depth.nan_to_num(0.0), valid, intrinsics[0], azimuth, coverage, generator)
        rgb = image_tensor(data.path(entry["rgb"]), 384)
        alpha = box(synthetic.float(), 5)
        noise = args.noise * torch.randn(rgb.shape, generator=generator)
        dark = (rgb * (1 - alpha * (1 - args.darkness)) + alpha * noise).clamp(0, 1)
        truth = (alpha > 0.5) | shadow

        stem = str(entry["rgb"]).removesuffix("_rgb.png")
        paths = {key: f"{stem}_ridge_{key}" for key in ("rgb.png", "shadow.png", "features.npy")}
        Image.fromarray((dark.permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)).save(data.path(paths["rgb.png"]))
        Image.fromarray(truth.numpy().astype(np.uint8) * 255).save(data.path(paths["shadow.png"]))
        records.append({**entry, "synthetic_rgb": paths["rgb.png"], "synthetic_shadow": paths["shadow.png"],
                        "synthetic_features": paths["features.npy"],
                        "synthetic_sun": {"azimuth_deg": azimuth, "coverage": round(coverage, 3)}})
        frames.append({**entry, "rgb": paths["rgb.png"], "features": paths["features.npy"], "shadow": paths["shadow.png"]})
        inside = (alpha > 0.5) & valid
        stats.append((float(inside.float().sum() / valid.float().sum().clamp_min(1)),
                      float(dark.mean(dim=0)[inside].mean()) if inside.any() else float("nan")))
        if args.preview and len(shown) < 4 and number // max(len(entries) // 4, 1) == len(shown) \
                and number % len(args.azimuths) == len(shown) % len(args.azimuths):
            shown.append((rgb, dark, truth, azimuth))

    for path, rows in ((args.output, records), (args.frames_output, frames)):
        Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows))
    share = np.array(stats)
    print(f"{len(records)} frames, synthetic shadow covers {np.nanmean(share[:, 0]):.3f} of valid pixels, "
          f"mean brightness inside {np.nanmean(share[:, 1]):.3f}")
    if args.preview:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        figure, axes = plt.subplots(len(shown), 3, figsize=(12, 4 * len(shown)), squeeze=False)
        for row, (rgb, dark, truth, azimuth) in zip(axes, shown):
            for axis, image, title in zip(row, (rgb.permute(1, 2, 0), dark.permute(1, 2, 0), truth),
                                          ("original", f"synthetic shadow (azimuth {azimuth:.0f})", "shadow mask")):
                axis.imshow(image.numpy(), cmap="gray" if image.ndim == 2 else None)
                axis.set_title(title)
                axis.axis("off")
        figure.tight_layout()
        figure.savefig(args.preview, dpi=70)


if __name__ == "__main__":
    main()
