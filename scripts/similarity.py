import argparse
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from meld.features import pick_device
from meld.geometry import project_memory
from scripts.evaluate import MemoryControl, load_model, terrain, use_history
from scripts.train import dataset, move, predict


def pool(x, patch):
    shape = x.shape[:-2]
    return F.avg_pool2d(x.reshape(-1, 1, *x.shape[-2:]).float(), patch).reshape(*shape, -1)


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--history-from", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-labels", action="store_true")
    parser.add_argument("--min-pixels", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args(argv)

    device = torch.device(pick_device())
    model, config, _ = load_model(args.checkpoint)
    model = model.to(device)
    tolerance = use_history(config, args.history_from)
    data = MemoryControl(dataset(config, args.manifest), labels=not args.no_labels, tolerance=tolerance, true_history=True)
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=4)
    stats = data.data.cross_light_stats
    names = sorted({terrain(window[-1]) for window in data.data.windows})
    columns = {key: [] for key in ("similarity", "current_brightness", "history_brightness", "pixels", "shadow_pixels",
                                   "seen_pixels", "base_error", "memory_error", "window", "terrain", "sun_change")}

    for batch in loader:
        batch = move(batch, device)
        history_depth, history_valid = batch.pop("history_depth"), batch.pop("history_valid")
        features = batch["features"]
        patch = config["image_size"] // int(features.shape[2] ** 0.5)
        base = model.head(features[:, -1])
        memory = predict(model, batch)

        coverage = pool(history_valid, patch)
        depth = pool(history_depth * history_valid, patch) / coverage.clamp_min(1e-6)
        brightness = pool(batch["rgb"].mean(dim=2), patch)
        extra = torch.cat([features[:, :-1], brightness[:, :-1, :, None]], dim=-1)
        projected, confidence = project_memory(extra, depth, batch["poses"][:, :-1], batch["intrinsics"][:, :-1],
                                               batch["poses"][:, -1], batch["intrinsics"][:, -1], coverage > 0.5,
                                               config["image_size"])
        similarity = F.cosine_similarity(projected[..., :-1], features[:, -1], dim=-1)

        valid, target = batch["valid"], batch["depth"]
        area = patch * patch
        pixels = pool(valid, patch) * area
        shadow = pool(valid & batch["shadow"], patch) * area
        seen = pool(batch["seen"], patch) * area if "seen" in batch else torch.zeros_like(pixels)
        errors = [pool(torch.where(valid, (p - target).abs() / target.clamp_min(1e-3), 0), patch) * area for p in (base, memory)]

        keep = (confidence[..., 0] > 0) & (pixels >= args.min_pixels)
        rows, cells = keep.nonzero(as_tuple=True)
        index = batch["index"][rows]
        values = {
            "similarity": similarity[rows, cells], "current_brightness": brightness[rows, -1, cells],
            "history_brightness": projected[rows, cells, -1], "pixels": pixels[rows, cells],
            "shadow_pixels": shadow[rows, cells], "seen_pixels": seen[rows, cells],
            "base_error": errors[0][rows, cells], "memory_error": errors[1][rows, cells], "window": index,
        }
        for key, value in values.items():
            columns[key].append(value.cpu().numpy())
        windows = index.cpu().tolist()
        columns["terrain"].append(np.array([names.index(terrain(data.data.windows[i][-1])) for i in windows]))
        columns["sun_change"].append(np.array([stats[i][2] for i in windows], dtype=np.float32))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, terrains=np.array(names), **{key: np.concatenate(value) for key, value in columns.items()})
    print(f"{sum(len(v) for v in columns['similarity'])} patches from {len(data)} windows -> {args.output}")


if __name__ == "__main__":
    main()
