import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from meld.data import depth_tensor, image_tensor
from meld.features import pick_device
from meld.models import IMAGE_MODELS, build_model
from meld.visibility import visibility_labels
from scripts.train import dataset, move, parameter_counts, predict

MEMORY_MODES = ("normal", "shuffled", "shuffled_all", "off")


def terrain(item):
    return item.get("terrain", item["sequence_id"])


class MemoryControl(Dataset):

    def __init__(self, data, mode="normal", labels=False, tolerance=0.05, pose_noise=(0.0, 0.0), true_history=False,
                 variant=None):
        if mode not in MEMORY_MODES:
            raise ValueError(mode)
        self.data = data
        self.mode = mode
        self.labels = labels
        self.tolerance = tolerance
        self.pose_noise = pose_noise
        self.true_history = true_history
        self.variant = variant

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

    def add_noise(self, sample, index):
        shift, angle = self.pose_noise
        generator = torch.Generator().manual_seed(index)
        poses = sample["poses"].clone()
        for k in range(poses.shape[0] - 1):
            direction = torch.randn(3, generator=generator)
            poses[k, :3, 3] += shift * direction / direction.norm()
            axis = torch.randn(3, generator=generator)
            axis = axis / axis.norm()
            cross = torch.tensor([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
            theta = torch.deg2rad(torch.tensor(angle))
            rotation = torch.eye(3) + torch.sin(theta) * cross + (1 - torch.cos(theta)) * cross @ cross
            poses[k, :3, :3] = rotation @ poses[k, :3, :3]
        sample["poses"] = poses

    def add_true_history(self, sample, index):
        maps = [self.data.depth_maps(item) for item in self.data.windows[index][:-1]]
        sample["history_depth"] = torch.stack([m[0] for m in maps]).nan_to_num(0.0)
        sample["history_valid"] = torch.stack([m[1] for m in maps]).float()

    def use_variant(self, sample, index):
        item = self.data.windows[index][-1]
        missing = [f"{self.variant}_{key}" for key in ("rgb", "features", "shadow") if f"{self.variant}_{key}" not in item]
        if missing:
            raise KeyError(f"{item['sequence_id']} frame {item['frame_index']} has no {missing}")
        size = self.data.image_size
        sample["rgb"][-1] = image_tensor(self.data.path(item[f"{self.variant}_rgb"]), size)
        if self.data.with_features:
            sample["features"][-1] = self.data.load_features(item[f"{self.variant}_features"])
        sample["shadow"] = depth_tensor(self.data.path(item[f"{self.variant}_shadow"]), size) > 0

    def __getitem__(self, index):
        sample = self.data[index]
        sample["index"] = torch.tensor(index)
        if self.variant:
            self.use_variant(sample, index)
        if self.labels and len(self.data.windows[index]) > 1:
            self.add_labels(sample, index)
        if self.true_history and len(self.data.windows[index]) > 1:
            self.add_true_history(sample, index)
        if any(self.pose_noise) and sample["poses"].shape[0] > 1:
            self.add_noise(sample, index)
        if self.mode == "off" or sample["features"].shape[0] < 2:
            if self.mode == "off":
                for key in ("features", "rgb", "poses", "intrinsics"):
                    sample[key] = sample[key][-1:]
            return sample
        if self.mode in ("shuffled", "shuffled_all"):
            window = self.data.windows[self.donor(index)]
            history = torch.stack([self.data.load_features(item["features"]) for item in window[:-1]])
            sample["features"] = torch.cat([history, sample["features"][-1:]])
            if sample["rgb"].shape[0] > 1:
                size = self.data.image_size
                images = torch.stack([image_tensor(self.data.path(item["rgb"]), size) for item in window[:-1]])
                sample["rgb"] = torch.cat([images, sample["rgb"][-1:]])
            if self.mode == "shuffled_all" and len(window) == sample["poses"].shape[0]:
                poses, intrinsics = self.data.cameras(window)
                moved = sample["poses"][-1] @ torch.linalg.inv(poses[-1]) @ poses[:-1]
                sample["poses"] = torch.cat([moved, sample["poses"][-1:]])
                sample["intrinsics"] = torch.cat([intrinsics[:-1], sample["intrinsics"][-1:]])
        return sample


GROUPS = ("overall", "shadow", "lit", "shadow_seen", "shadow_never")
SCALED = ("overall", "shadow", "lit")


def accumulate(store, name, pred, target):
    p, t = pred.clamp_min(1e-3), target.clamp_min(1e-3)
    error = p - t
    ratio = torch.maximum(p / t, t / p)
    total = store.setdefault(name, {"relative": 0.0, "square": 0.0, "delta1": 0, "pixels": 0})
    total["relative"] += (error.abs() / t).sum().item()
    total["square"] += error.square().sum().item()
    total["delta1"] += (ratio < 1.25).sum().item()
    total["pixels"] += t.numel()


def summarize(total):
    n = total["pixels"]
    return {
        "absrel": total["relative"] / n if n else None,
        "rmse": (total["square"] / n) ** 0.5 if n else None,
        "delta1": total["delta1"] / n if n else None,
        "pixels": n,
    }


MIN_SCALE_PIXELS = 500


@torch.no_grad()
def evaluate(model, loader, device, reference_focal=None):
    device = torch.device(device)
    windows_of = loader.dataset.data.windows
    stats = getattr(loader.dataset.data, "cross_light_stats", None)
    totals, per_terrain, per_window = {}, {}, []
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
        if reference_focal:
            pred = pred * (batch["intrinsics"][:, -1, 0, 0] / reference_focal)[:, None, None]
        if "seen" in batch:
            occluded += int(batch["occluded"].sum())
        for b in range(pred.shape[0]):
            valid, dark = batch["valid"][b], batch["shadow"][b]
            if not valid.any():
                continue
            masks = {"overall": valid, "shadow": valid & dark, "lit": valid & ~dark}
            if "seen" in batch:
                masks["shadow_seen"] = batch["seen"][b]
                masks["shadow_never"] = valid & dark & ~batch["seen"][b]
            p, t = pred[b], batch["depth"][b]
            scaled = p * (t[valid].median() / p[valid].median().clamp_min(1e-3))
            index = int(batch["index"][b])
            terrain_totals = per_terrain.setdefault(terrain(windows_of[index][-1]), {})
            current = windows_of[index][-1]
            record = {"index": index, "terrain": terrain(current), "frame": [current["sequence_id"], current["frame_index"]]}
            if stats:
                record["history"], record["distance"], record["sun_change"], record["rise"] = stats[index]
            relative = (p - t).abs() / t.clamp_min(1e-3)
            for name, mask in masks.items():
                record[name] = [relative[mask].sum().item(), int(mask.sum())]
            if int(valid.sum()) >= MIN_SCALE_PIXELS:
                record["scale"] = (p[valid].median() / t[valid].median()).item()
                relative = (scaled - t).abs() / t.clamp_min(1e-3)
                for name in SCALED:
                    record[f"{name}_scaled"] = [relative[masks[name]].sum().item(), int(masks[name].sum())]
            per_window.append(record)
            for name, mask in masks.items():
                if not mask.any():
                    continue
                for store in (totals, terrain_totals):
                    accumulate(store, name, p[mask], t[mask])
                    if name in SCALED and int(valid.sum()) >= MIN_SCALE_PIXELS:
                        accumulate(store, f"{name}_scaled", scaled[mask], t[mask])

    results = {name: summarize(totals.get(name, {"pixels": 0})) for name in GROUPS + tuple(f"{g}_scaled" for g in SCALED)}
    shadow_pixels = results["shadow"]["pixels"]
    if results["shadow_seen"]["pixels"] or results["shadow_never"]["pixels"]:
        results["labels"] = {
            "seen_share_of_shadow": results["shadow_seen"]["pixels"] / max(shadow_pixels, 1),
            "occluded_share_of_shadow": occluded / max(shadow_pixels, 1),
        }
    results["model_ms_per_window"] = 1000 * model_seconds / max(windows, 1)
    results["per_terrain"] = per_terrain
    results["per_window"] = per_window
    return results


def load_model(path, kind=None, lit_threshold=None):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    config = dict(checkpoint["config"])
    if kind:
        config["model"] = kind
    if lit_threshold is not None:
        config["lit_threshold"] = lit_threshold
    model = build_model(config)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), config, checkpoint


def use_history(config, path):
    other = yaml.safe_load(Path(path).read_text())
    for key in ("history", "history_spacing", "history_source", "cross_light"):
        if key in other:
            config[key] = other[key]
    return other.get("label_tolerance", 0.05)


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
    parser.add_argument("--history-from", help="take history_source, cross_light limits and label_tolerance from this config")
    parser.add_argument("--as-swap", action="store_true", help="score a Base checkpoint as the no-training history swap")
    parser.add_argument("--as-hybrid", action="store_true", help="MELD-G checkpoint plus Swap-in depth on dark pixels")
    parser.add_argument("--true-history", action="store_true", help="use true history depth (a Base checkpoint is scored as Swap-in)")
    parser.add_argument("--pose-noise", type=float, nargs=2, default=(0.0, 0.0), metavar=("METERS", "DEGREES"))
    parser.add_argument("--sun", choices=("higher", "lower"), help="only history with the sun higher / lower")
    parser.add_argument("--history", type=int, help="override the number of history frames (0 for single images)")
    parser.add_argument("--reference-focal", type=float,
                        help="fx of the training camera at the model resolution; rescales depth for other cameras")
    parser.add_argument("--no-labels", action="store_true", help="skip the seen-before / never-seen shadow labels")
    parser.add_argument("--lit-threshold", type=float, help="override the darkness threshold of Swap-in and MELD-G")
    parser.add_argument("--label-tolerance", type=float,
                        help="relative depth agreement for a history point to count as the same surface")
    parser.add_argument("--current-variant", help="score the <name>_rgb/_features/_shadow version of each current frame")
    parser.add_argument("--history-file", help="JSON list of current frames and their history frames")
    args = parser.parse_args()
    trained = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["config"]["model"]
    kind = "meld_g_swap" if args.as_hybrid else None
    if args.as_swap or (args.true_history and trained == "base"):
        kind = f"{trained}_swap" if trained in IMAGE_MODELS else "swap"
    model, config, checkpoint = load_model(args.checkpoint, kind, args.lit_threshold)
    tolerance = use_history(config, args.history_from) if args.history_from else 0.05
    if args.history_source:
        config["history_source"] = args.history_source
    if args.label_tolerance is not None:
        tolerance = args.label_tolerance
    if args.history is not None:
        config["history"] = args.history
        if args.history == 0:
            config["history_source"] = "previous"
    if args.sun:
        config["cross_light"] = {**config.get("cross_light", {}), "sun": args.sun}
    if args.history_file:
        config["history_file"] = args.history_file
    device = torch.device(pick_device())
    model = model.to(device)
    data = MemoryControl(dataset(config, args.manifest), args.memory, labels=not args.no_labels, tolerance=tolerance,
                         pose_noise=tuple(args.pose_noise), true_history=args.true_history, variant=args.current_variant)
    loader = DataLoader(data, batch_size=config["batch_size"], num_workers=config.get("num_workers", 2))
    results = evaluate(model, loader, device, args.reference_focal)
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
    results["label_tolerance"] = None if args.no_labels else tolerance
    results["manifest"] = args.manifest
    results["reference_focal"] = args.reference_focal
    results["max_depth_m"] = config.get("max_depth", 15.0)
    results["pose_noise"] = list(args.pose_noise)
    results["sun"] = args.sun
    results["lit_threshold"] = config.get("lit_threshold")
    results["true_history"] = args.true_history
    results["current_variant"] = args.current_variant
    results["history_file"] = args.history_file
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
