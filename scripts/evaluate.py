import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from meld.models import build_model
from meld.visibility import visibility_labels
from scripts.train import dataset, move, parameter_counts, predict

MEMORY_MODES = ("normal", "shuffled", "off")


def terrain(item):
    return item.get("terrain", item["sequence_id"])


class MemoryControl(Dataset):
    """normal, shuffled (history features from a window of another terrain) or off (current frame only).
    With labels=True, also adds seen-before / never-seen labels for current shadow pixels from the true history."""

    def __init__(self, data, mode="normal", labels=False, tolerance=0.05):
        if mode not in MEMORY_MODES:
            raise ValueError(mode)
        self.data = data
        self.mode = mode
        self.labels = labels
        self.tolerance = tolerance

    def __len__(self):
        return len(self.data)

    def donor(self, index):
        windows = self.data.windows
        own = terrain(windows[index][-1])
        start = (index + len(windows) // 2) % len(windows)
        for step in range(len(windows)):
            candidate = (start + step) % len(windows)
            if terrain(windows[candidate][-1]) != own:
                return candidate
        return start

    def add_labels(self, sample, index):
        window = self.data.windows[index]
        maps = [self.data.depth_maps(item) for item in window[:-1]]
        poses, intrinsics = self.data.cameras(window)
        sample["seen"], sample["occluded"] = visibility_labels(
            torch.stack([m[0] for m in maps]), torch.stack([m[1] for m in maps]), torch.stack([m[2] for m in maps]),
            poses, intrinsics, sample["depth"], sample["valid"], sample["shadow"], self.tolerance,
        )

    def __getitem__(self, index):
        sample = self.data[index]
        if self.labels and len(self.data.windows[index]) > 1:
            self.add_labels(sample, index)
        if self.mode == "off" or sample["features"].shape[0] < 2:
            if self.mode == "off":
                for key in ("features", "rgb", "poses", "intrinsics"):
                    sample[key] = sample[key][-1:]
            return sample
        if self.mode == "shuffled":
            window = self.data.windows[self.donor(index)]
            history = torch.stack([self.data.load_features(item["features"]) for item in window[:-1]])
            sample["features"] = torch.cat([history, sample["features"][-1:]])
        return sample


@torch.no_grad()
def evaluate(model, loader, device):
    device = torch.device(device)
    groups = ("overall", "shadow", "lit", "shadow_seen", "shadow_never")
    totals = {name: {"relative": 0.0, "square": 0.0, "delta1": 0, "pixels": 0} for name in groups}
    occluded = 0
    model_seconds = 0.0
    windows = 0
    for batch in loader:
        batch = move(batch, device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        tick = time.time()
        pred = predict(model, batch)
        if device.type == "cuda":
            torch.cuda.synchronize()
        model_seconds += time.time() - tick
        windows += pred.shape[0]
        target = batch["depth"]
        valid, shadow = batch["valid"], batch["valid"] & batch["shadow"]
        masks = {"overall": valid, "shadow": shadow, "lit": valid & ~batch["shadow"]}
        if "seen" in batch:
            masks["shadow_seen"] = batch["seen"]
            masks["shadow_never"] = shadow & ~batch["seen"]
            occluded += int(batch["occluded"].sum())
        for name, mask in masks.items():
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
    shadow_pixels = totals["shadow"]["pixels"]
    if totals["shadow_seen"]["pixels"] or totals["shadow_never"]["pixels"]:
        results["labels"] = {
            "seen_share_of_shadow": totals["shadow_seen"]["pixels"] / max(shadow_pixels, 1),
            "occluded_share_of_shadow": occluded / max(shadow_pixels, 1),
        }
    results["model_ms_per_window"] = 1000 * model_seconds / max(windows, 1)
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
    parser.add_argument("--memory", choices=MEMORY_MODES, default="normal")
    parser.add_argument("--history-source", choices=("previous", "other_sun"),
                        help="override which frames form the history (and so which current frames are scored)")
    parser.add_argument("--history-from", help="take history_source and cross_light limits from this config")
    parser.add_argument("--as-swap", action="store_true", help="score a Base checkpoint as the no-training history swap")
    parser.add_argument("--no-labels", action="store_true", help="skip the seen-before / never-seen shadow labels")
    parser.add_argument("--label-tolerance", type=float, default=0.05,
                        help="relative depth agreement for a history point to count as the same surface")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = dict(checkpoint["config"])
    if args.history_source:
        config["history_source"] = args.history_source
    if args.history_from:
        other = yaml.safe_load(Path(args.history_from).read_text())
        for key in ("history", "history_spacing", "history_source", "cross_light"):
            if key in other:
                config[key] = other[key]
    if args.as_swap:
        config["model"] = "swap"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    data = MemoryControl(dataset(config, args.manifest), args.memory, labels=not args.no_labels, tolerance=args.label_tolerance)
    loader = DataLoader(data, batch_size=config["batch_size"], num_workers=config.get("num_workers", 2))
    results = evaluate(model, loader, device)
    results["model"] = config["model"]
    results["memory"] = args.memory
    results["history_source"] = config.get("history_source", "previous")
    results["seed"] = checkpoint.get("seed")
    results["parameters"] = checkpoint.get("parameters") or parameter_counts(model)
    results["checkpoint_step"] = checkpoint["step"]
    results["batch_size"] = config["batch_size"]
    results["checkpoint_examples"] = checkpoint["step"] * config["batch_size"]
    results["budget_steps"] = config["steps"]
    results["budget_examples"] = config["steps"] * config["batch_size"]
    results["windows"] = len(data)
    results["label_tolerance"] = None if args.no_labels else args.label_tolerance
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
