import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from meld.models import build_model
from scripts.train import dataset, move, predict


@torch.no_grad()
def evaluate(model, loader, device):
    totals = {name: {"relative": 0.0, "square": 0.0, "delta1": 0, "pixels": 0} for name in ("overall", "shadow")}
    for batch in loader:
        batch = move(batch, device)
        pred = predict(model, batch)
        target = batch["depth"]
        for name, mask in (("overall", batch["valid"]), ("shadow", batch["valid"] & batch["shadow"])):
            if not mask.any():
                continue
            p = pred[mask].clamp_min(1e-3)
            t = target[mask].clamp_min(1e-3)
            error = p - t
            ratio = torch.maximum(p / t, t / p)
            totals[name]["relative"] += (error.abs() / t).sum().item()
            totals[name]["square"] += error.square().sum().item()
            totals[name]["delta1"] += (ratio < 1.25).sum().item()
            totals[name]["pixels"] += t.numel()

    results = {}
    for name, total in totals.items():
        n = total["pixels"]
        results[name] = {
            "absrel": total["relative"] / n if n else None,
            "rmse": (total["square"] / n) ** 0.5 if n else None,
            "delta1": total["delta1"] / n if n else None,
            "pixels": n,
        }
    return results


@torch.no_grad()
def save_figure(model, data, indices, path, device):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(indices), 4, figsize=(16, 4 * len(indices)), squeeze=False)
    for row, index in enumerate(indices):
        sample = data[index]
        batch = move({key: value[None] for key, value in sample.items()}, device)
        pred = predict(model, batch)[0].cpu()
        depth, valid = sample["depth"], sample["valid"]
        top = float(depth[valid].quantile(0.98)) if valid.any() else float(pred.max())
        error = torch.where(valid, (pred - depth).abs() / depth.clamp_min(1e-3), torch.nan)
        panels = [
            (sample["rgb"][-1].permute(1, 2, 0), "RGB (current frame)", {}),
            (torch.where(valid, depth, torch.nan), "ground truth (m)", {"cmap": "magma_r", "vmin": 0, "vmax": top}),
            (pred, "prediction (m)", {"cmap": "magma_r", "vmin": 0, "vmax": top}),
            (error, "abs. rel. error", {"cmap": "viridis", "vmin": 0, "vmax": 0.5}),
        ]
        for axis, (image, title, options) in zip(axes[row], panels):
            shown = axis.imshow(image.numpy(), **options)
            axis.set_title(f"{title} [window {index}]")
            axis.axis("off")
            if options:
                figure.colorbar(shown, ax=axis, fraction=0.046)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=80)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output")
    parser.add_argument("--figure", help="PNG of RGB, ground truth and prediction for a few windows")
    parser.add_argument("--figure-windows", type=int, default=3)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    data = dataset(config, args.manifest)
    loader = DataLoader(data, batch_size=config["batch_size"], num_workers=config.get("num_workers", 2))
    results = evaluate(model, loader, device)
    results["checkpoint_step"] = checkpoint["step"]
    results["windows"] = len(data)
    results["max_depth_m"] = config.get("max_depth", 15.0)
    print(json.dumps(results, indent=2))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2) + "\n")
    if args.figure:
        count = min(args.figure_windows, len(data))
        indices = torch.linspace(0, len(data) - 1, count).long().tolist()
        save_figure(model, data, indices, args.figure, device)
        print("wrote", args.figure)


if __name__ == "__main__":
    main()
