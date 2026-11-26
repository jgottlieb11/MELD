import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from meld.data import cross_light_windows
from meld.geometry import reproject_depth
from meld.models import build_model
from scripts.train import dataset, move

ESTIMATES = ("base_current", "base_history_latest", "base_history_nearest", "true_history_latest", "true_history_nearest")
GROUPS = ("shadow_covered", "lit_covered")


class WithHistoryDepth(Dataset):
    def __init__(self, data, indices):
        self.data = data
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, position):
        index = self.indices[position]
        sample = self.data[index]
        maps = [self.data.depth_maps(item) for item in self.data.windows[index][:-1]]
        sample["history_depth"] = torch.stack([depth for depth, _, _ in maps])
        sample["history_valid"] = torch.stack([valid for _, valid, _ in maps])
        sample["index"] = torch.tensor(index)
        return sample


def fuse(reprojected):
    latest = torch.full_like(reprojected[0], float("inf"))
    for frame in reprojected:
        hit = torch.isfinite(frame)
        latest[hit] = frame[hit]
    nearest = reprojected.min(dim=0).values
    return latest, nearest


@torch.no_grad()
def window_estimates(head, batch, lit_threshold):
    features = batch["features"][0]
    predicted = head(features)
    history = predicted[:-1]
    lit = batch["rgb"][0, :-1].mean(dim=1) >= lit_threshold
    poses, intrinsics = batch["poses"][0], batch["intrinsics"][0]
    args = (poses[:-1], intrinsics[:-1], poses[-1], intrinsics[-1])
    base_latest, base_nearest = fuse(reproject_depth(history, lit, *args))
    true_keep = lit & batch["history_valid"][0]
    true_latest, true_nearest = fuse(reproject_depth(batch["history_depth"][0], true_keep, *args))
    return {
        "base_current": predicted[-1],
        "base_history_latest": base_latest,
        "base_history_nearest": base_nearest,
        "true_history_latest": true_latest,
        "true_history_nearest": true_nearest,
    }


ORDER_HELP = {
    "fixed": "drive 0 is the earlier visit, then frame order",
    "either": "the other drive is the earlier visit; within a drive, earlier frames only",
    "any": "any time, including later frames",
}


def relative_error(prediction, target):
    return (prediction.clamp_min(1e-3) - target).abs() / target


def run(head, loader, device, lit_threshold, keep_examples=3):
    sums = {group: {name: 0.0 for name in ESTIMATES + ("oracle_pick",)} for group in GROUPS}
    sums["shadow_fused"] = {"base_current": 0.0, "fused": 0.0, "fused_true": 0.0, "dark_swap": 0.0}
    sums["all_valid"] = {"base_current": 0.0, "dark_swap": 0.0}
    dark_counts = {"dark": 0, "dark_shadow": 0, "swapped": 0, "valid": 0}
    closer = {group: 0 for group in GROUPS}
    pixels = {"shadow": 0, "lit": 0, **{group: 0 for group in GROUPS}}
    examples = []
    for batch in loader:
        batch = move(batch, device)
        estimates = window_estimates(head, batch, lit_threshold)
        target = batch["depth"][0]
        valid = batch["valid"][0]
        shadow = valid & batch["shadow"][0]
        lit = valid & ~batch["shadow"][0]
        covered = torch.isfinite(estimates["base_history_latest"]) & torch.isfinite(estimates["true_history_latest"])
        errors = {name: relative_error(value, target) for name, value in estimates.items()}

        for group, mask in (("shadow_covered", shadow & covered), ("lit_covered", lit & covered)):
            count = int(mask.sum())
            pixels[group] += count
            if not count:
                continue
            for name in ESTIMATES:
                sums[group][name] += errors[name][mask].sum().item()
            current, past = errors["base_current"][mask], errors["base_history_latest"][mask]
            sums[group]["oracle_pick"] += torch.minimum(current, past).sum().item()
            closer[group] += int((past < current).sum())
        pixels["shadow"] += int(shadow.sum())
        pixels["lit"] += int(lit.sum())

        fused = torch.where(shadow & covered, estimates["base_history_latest"], estimates["base_current"])
        sums["shadow_fused"]["base_current"] += errors["base_current"][shadow].sum().item()
        sums["shadow_fused"]["fused"] += relative_error(fused, target)[shadow].sum().item()
        fused_true = torch.where(shadow & covered, estimates["true_history_latest"], estimates["base_current"])
        sums["shadow_fused"]["fused_true"] += relative_error(fused_true, target)[shadow].sum().item()

        dark = valid & (batch["rgb"][0, -1].mean(dim=0) < lit_threshold)
        swapped = dark & torch.isfinite(estimates["base_history_latest"])
        dark_error = relative_error(torch.where(swapped, estimates["base_history_latest"], estimates["base_current"]), target)
        sums["shadow_fused"]["dark_swap"] += dark_error[shadow].sum().item()
        sums["all_valid"]["base_current"] += errors["base_current"][valid].sum().item()
        sums["all_valid"]["dark_swap"] += dark_error[valid].sum().item()
        dark_counts["dark"] += int(dark.sum())
        dark_counts["dark_shadow"] += int((dark & shadow).sum())
        dark_counts["swapped"] += int(swapped.sum())
        dark_counts["valid"] += int(valid.sum())

        if len(examples) < keep_examples and (shadow & covered).float().mean() > 0.05:
            examples.append({
                "index": int(batch["index"][0]),
                "rgb": batch["rgb"][0, -1].cpu(),
                "target": torch.where(valid, target, torch.nan).cpu(),
                "current": torch.where(valid, errors["base_current"], torch.nan).cpu(),
                "history": torch.where(valid & covered, errors["base_history_latest"], torch.nan).cpu(),
                "shadow_covered": (shadow & covered).cpu(),
            })

    def share(value, n):
        return value / n if n else float("nan")

    summary = {"windows": len(loader.dataset)}
    for group in GROUPS:
        n = pixels[group]
        base = "shadow" if group.startswith("shadow") else "lit"
        summary[group] = {
            "share_of_pixels": share(n, pixels[base]),
            "history_closer": share(closer[group], n),
            **{f"absrel_{name}": share(value, n) for name, value in sums[group].items()},
        }
    n = pixels["shadow"]
    summary["all_shadow"] = {f"absrel_{name}": share(value, n) for name, value in sums["shadow_fused"].items()}
    summary["all_valid"] = {f"absrel_{name}": share(value, dark_counts["valid"]) for name, value in sums["all_valid"].items()}
    summary["dark_gate"] = {
        "dark_share_of_valid": share(dark_counts["dark"], dark_counts["valid"]),
        "dark_that_is_shadow": share(dark_counts["dark_shadow"], dark_counts["dark"]),
        "shadow_that_is_dark": share(dark_counts["dark_shadow"], n),
        "swapped_share_of_valid": share(dark_counts["swapped"], dark_counts["valid"]),
    }
    return summary, examples


def print_table(results, history):
    print(f"AbsRel, up to {history} history frames, lit history pixels reprojected into the current view; "
          "frames = current frames scored (same-sun and 'other sun' rows share them)")
    print("covered = current shadow pixels seen lit in the history; all shadow = every current shadow pixel")
    header = ("history", "frames", "covered", "Base cur", "Base hist", "true hist", "hist closer",
              "all: Base", "+Base hist", "+true hist")
    print(f"{header[0]:<22s}" + "".join(f"{name:>12s}" for name in header[1:]))
    for label, summary in results.items():
        covered, shadow = summary["shadow_covered"], summary["all_shadow"]
        values = (
            label, str(summary["windows"]), f"{covered['share_of_pixels']:.1%}",
            f"{covered['absrel_base_current']:.4f}", f"{covered['absrel_base_history_latest']:.4f}",
            f"{covered['absrel_true_history_latest']:.4f}", f"{covered['history_closer']:.1%}",
            f"{shadow['absrel_base_current']:.4f}", f"{shadow['absrel_fused']:.4f}", f"{shadow['absrel_fused_true']:.4f}",
        )
        print(f"{values[0]:<22s}" + "".join(f"{value:>12s}" for value in values[1:]))
    print()
    print("brightness gate (what the swap-in model uses, no shadow masks): swap dark current pixels with Base history")
    header = ("history", "dark=shadow", "shadow dark", "swapped", "shadow: Base", "+dark swap", "all: Base", "+dark swap")
    print(f"{header[0]:<22s}" + "".join(f"{name:>13s}" for name in header[1:]))
    for label, summary in results.items():
        gate, shadow, every = summary["dark_gate"], summary["all_shadow"], summary["all_valid"]
        values = (
            label, f"{gate['dark_that_is_shadow']:.1%}", f"{gate['shadow_that_is_dark']:.1%}",
            f"{gate['swapped_share_of_valid']:.1%}",
            f"{shadow['absrel_base_current']:.4f}", f"{shadow['absrel_dark_swap']:.4f}",
            f"{every['absrel_base_current']:.4f}", f"{every['absrel_dark_swap']:.4f}",
        )
        print(f"{values[0]:<22s}" + "".join(f"{value:>13s}" for value in values[1:]))


def save_figure(examples, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(len(examples), 5, figsize=(20, 4 * len(examples)), squeeze=False)
    for row, example in enumerate(examples):
        panels = (
            (example["rgb"].permute(1, 2, 0).numpy(), f"current RGB [window {example['index']}]", {}),
            (example["shadow_covered"].numpy(), "shadow and covered by lit history", {"cmap": "gray"}),
            (example["target"].numpy(), "true depth (m)", {"cmap": "viridis"}),
            (example["current"].numpy(), "Base current, rel. error", {"cmap": "magma", "vmin": 0, "vmax": 0.5}),
            (example["history"].numpy(), "Base history reprojected, rel. error", {"cmap": "magma", "vmin": 0, "vmax": 0.5}),
        )
        for axis, (image, title, options) in zip(axes[row], panels):
            shown = axis.imshow(image, **options)
            axis.set_title(title)
            axis.axis("off")
            if image.ndim == 2 and "gray" not in options.values():
                figure.colorbar(shown, ax=axis, fraction=0.046)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=80)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--windows", type=int, default=400)
    parser.add_argument("--lit-threshold", type=float, default=0.1)
    parser.add_argument("--spacing", type=int, nargs="+", default=[1], help="frames between history frames")
    parser.add_argument("--cross-light", action="store_true",
                        help="also use the nearest frames of the same terrain under a different sun as history")
    parser.add_argument("--max-distance", type=float, default=2.0, help="cross-light: max camera distance (m)")
    parser.add_argument("--max-heading", type=float, default=30.0, help="cross-light: max view direction change (deg)")
    parser.add_argument("--min-sun-change", type=float, default=5.0, help="cross-light: min sun direction change (deg)")
    parser.add_argument("--order", choices=tuple(ORDER_HELP), default="either",
                        help="cross-light: which frames count as earlier")
    parser.add_argument("--allow-future", action="store_true", help="cross-light: same as --order any")
    parser.add_argument("--output")
    parser.add_argument("--figure", help="examples from the last row")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = {**checkpoint["config"], "model": "meld_g"}
    model = build_model({**config, "model": "base"})
    model.load_state_dict(checkpoint["model"])
    head = model.head.to(device).eval()
    history = config["history"]
    datasets = {spacing: dataset({**config, "history_spacing": spacing}, args.manifest) for spacing in args.spacing}
    windows = {f"same sun, {s * history} back": {(w[-1]["sequence_id"], w[-1]["frame_index"]): w for w in data.windows}
               for s, data in datasets.items()}
    same_sun = dict(windows)
    rows = {}
    if args.cross_light:
        entries = [json.loads(line) for line in open(args.manifest) if line.strip()]
        if not all(e.get("sun") and "terrain" in e for e in entries):
            raise ValueError(f"{args.manifest} has no sun/terrain fields; rerun prepare_omnilrs")
        targets = [w[-1] for w in next(iter(windows.values())).values()]
        suns = {}
        for e in entries:
            suns.setdefault(e["terrain"], set()).add((round(e["sun"]["elevation_deg"], 1), round(e["sun"]["azimuth_deg"], 1)))
        print(f"sun directions per val terrain: {sorted(len(v) for v in suns.values())}")
        order = "any" if args.allow_future else args.order
        print(f"cross-light history order: {ORDER_HELP[order]}")
        for sun in (None, "higher", "lower"):
            crossed, stats = cross_light_windows(
                entries, targets, history, args.max_distance, args.max_heading, args.min_sun_change, order=order, sun=sun,
            )
            label = {None: "other sun", "higher": "other sun, higher", "lower": "other sun, lower"}[sun]
            print(f"{label}: history found for {len(crossed)} of {len(targets)} current frames", end="")
            if stats:
                frames, distance, change, rise = np.array(stats).T
                print(f"; per frame median {np.median(frames):.0f} history frames, camera {np.median(distance):.2f} m away, "
                      f"sun moved {np.median(change):.0f} deg, elevation change {np.median(rise):+.0f} deg")
            else:
                print()
            if crossed:
                rows[label] = crossed
        if "other sun" not in rows:
            raise SystemExit("no cross-light history; try a larger --max-distance or --max-heading")

    def pick(keys):
        keys = sorted(keys)
        return [keys[i] for i in np.linspace(0, len(keys) - 1, min(args.windows, len(keys))).astype(int)]

    common = set.intersection(*(set(w) for w in same_sun.values()))
    plan = {}
    if rows:
        anchor = pick(common & set(rows["other sun"]))
        plan = {label: (by_target, anchor) for label, by_target in same_sun.items()}
        for label, by_target in rows.items():
            plan[label] = (by_target, anchor if label == "other sun" else pick(common & set(by_target)))
    else:
        chosen = pick(common)
        plan = {label: (by_target, chosen) for label, by_target in same_sun.items()}
    data = next(iter(datasets.values()))
    results, examples = {}, []
    for label, (by_target, chosen) in plan.items():
        data.windows = [by_target[key] for key in chosen]
        loader = DataLoader(WithHistoryDepth(data, list(range(len(chosen)))), batch_size=1,
                            num_workers=config.get("num_workers", 2))
        results[label], found = run(head, loader, device, args.lit_threshold)
        if label == "other sun" or not rows:
            examples = found
    print_table(results, history)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2) + "\n")
    if args.figure and examples:
        save_figure(examples, args.figure)
        print("wrote", args.figure)


if __name__ == "__main__":
    main()
