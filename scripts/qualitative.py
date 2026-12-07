import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from meld.features import pick_device
from scripts.evaluate import MemoryControl, load_model, use_history
from scripts.train import dataset, move, predict

KINDS = {"swap": "swap", "hybrid": "meld_g_swap"}


def parse(spec):
    name, rest = spec.split("=", 1)
    path, _, kind = rest.partition(":")
    return name, path, KINDS[kind] if kind else None


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--history-from", required=True)
    parser.add_argument("--models", nargs="+", required=True, help="name=checkpoint or name=checkpoint:swap")
    parser.add_argument("--windows", nargs="+", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-error", type=float, default=0.5)
    args = parser.parse_args(argv)

    device = torch.device(pick_device())
    models = []
    for spec in args.models:
        name, path, kind = parse(spec)
        model, config, _ = load_model(path, kind)
        models.append((name, model.to(device)))
    config = {**config, "model": "swap"}
    tolerance = use_history(config, args.history_from)
    data = MemoryControl(dataset(config, args.manifest), labels=True, tolerance=tolerance)

    columns = 4 + len(models)
    figure, axes = plt.subplots(len(args.windows), columns, figsize=(2.6 * columns, 2.7 * len(args.windows)), squeeze=False)
    for row, index in enumerate(args.windows):
        sample = data[index]
        batch = move({key: value[None] for key, value in sample.items()}, device)
        depth, valid, shadow, seen = sample["depth"], sample["valid"], sample["shadow"], sample["seen"]
        top = float(depth[valid].quantile(0.98))
        labels = np.ones((*depth.shape, 3))
        labels[(valid & shadow).numpy()] = (0.85, 0.35, 0.2)
        labels[seen.numpy()] = (0.2, 0.45, 0.85)
        labels[(~valid).numpy()] = (0.6, 0.6, 0.6)
        panels = [
            (sample["rgb"][-1].permute(1, 2, 0).numpy(), "current", {}),
            (sample["rgb"][-2].permute(1, 2, 0).numpy(), "nearest history", {}),
            (torch.where(valid, depth, torch.nan).numpy(), "ground truth", {"cmap": "magma_r", "vmin": 0, "vmax": top}),
            (labels, "seen / never / lit", {}),
        ]
        dark = valid & shadow
        for name, model in models:
            prediction = predict(model, batch)[0].cpu()
            error = (prediction - depth).abs() / depth.clamp_min(1e-3)
            score = float(error[dark].mean()) if dark.any() else float("nan")
            panels.append((torch.where(valid, error, torch.nan).numpy(), f"{name} {score:.3f}",
                           {"cmap": "viridis", "vmin": 0, "vmax": args.max_error}))
        for axis, (image, title, options) in zip(axes[row], panels):
            axis.imshow(image, **options)
            axis.set_title(title, fontsize=9)
            axis.axis("off")
        axes[row, 0].text(-0.05, 0.5, f"window {index}", transform=axes[row, 0].transAxes, rotation=90,
                          va="center", ha="right", fontsize=9)
    figure.tight_layout()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=110)
    print("wrote", args.output)


if __name__ == "__main__":
    main()
