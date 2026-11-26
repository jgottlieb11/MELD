import argparse
import json
from pathlib import Path

import numpy as np
import torch

from meld.models import build_model
from scripts.train import dataset, move, predict

COLUMNS = [
    ("overall", "absrel"),
    ("overall", "rmse"),
    ("overall", "delta1"),
    ("shadow", "absrel"),
    ("shadow", "rmse"),
    ("shadow", "delta1"),
]
MAIN = {f"{g}_{n}" for g, n in COLUMNS}
EXTRA = [("lit", "absrel"), ("shadow_seen", "absrel"), ("shadow_never", "absrel")]


def load_metrics(paths):
    rows = []
    for path in paths:
        metrics = json.loads(Path(path).read_text())
        if "overall" not in metrics:
            continue
        row = {
            "model": metrics.get("model", Path(path).stem),
            "memory": metrics.get("memory", "normal"),
            "seed": metrics.get("seed"),
            "step": metrics.get("checkpoint_step"),
            "trainable": (metrics.get("parameters") or {}).get("trainable"),
            "examples": metrics.get("checkpoint_examples"),
            "budget": metrics.get("budget_examples"),
            "ms": metrics.get("model_ms_per_window"),
        }
        for group, name in COLUMNS:
            row[f"{group}_{name}"] = metrics[group][name]
        for group, name in EXTRA:
            row[f"{group}_{name}"] = (metrics.get(group) or {}).get(name)
        row["seen_share"] = (metrics.get("labels") or {}).get("seen_share_of_shadow")
        rows.append(row)
    return rows


def summarise(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["model"], row["memory"]), []).append(row)
    summary = []
    for (model, memory), items in groups.items():
        entry = {"model": model, "memory": memory, "seeds": len(items), "trainable": items[0]["trainable"], "budget": items[0]["budget"]}
        examples = [item["examples"] for item in items if item["examples"] is not None]
        entry["examples"] = float(np.mean(examples)) if examples else None
        times = [item["ms"] for item in items if item["ms"] is not None]
        entry["ms"] = float(np.mean(times)) if times else None
        for key in [f"{g}_{n}" for g, n in COLUMNS + EXTRA] + ["seen_share"]:
            values = np.array([item[key] for item in items if item.get(key) is not None], dtype=float)
            entry[key] = float(values.mean()) if len(values) else (float("nan") if key in MAIN else None)
            entry[f"{key}_std"] = float(values.std(ddof=1)) if len(values) > 1 else 0.0
        summary.append(entry)
    order = {"base": 0, "swap": 1, "meld_k": 2, "meld_g": 3}
    modes = {"normal": 0, "shuffled": 1, "off": 2}
    summary.sort(key=lambda e: (order.get(e["model"], 9), modes.get(e["memory"], 9)))
    return summary


def format_table(summary, reference="base"):
    base = next((e for e in summary if e["model"] == reference and e["memory"] == "normal"), None)
    header = f"{'model':8} {'memory':9} {'n':>2} | {'AbsRel':>15} {'RMSE m':>7} {'d1':>6} | {'shadow AbsRel':>15} {'RMSE m':>7} {'d1':>6} | {'vs base':>8} | {'trainable':>9} {'ms/win':>7} {'ex@best':>8} {'budget':>7}"
    lines = [header, "-" * len(header)]
    for e in summary:
        change = ""
        if base:
            change = f"{100 * (e['shadow_absrel'] / base['shadow_absrel'] - 1):+.1f}%"
        trainable = f"{e['trainable']:,}" if e["trainable"] is not None else "-"
        ms = f"{e['ms']:.1f}" if e["ms"] is not None else "-"
        examples = f"{e['examples'] / 1000:.1f}k" if e.get("examples") is not None else "-"
        budget = f"{e['budget'] / 1000:.0f}k" if e.get("budget") is not None else "-"
        lines.append(
            f"{e['model']:8} {e['memory']:9} {e['seeds']:>2} | "
            f"{e['overall_absrel']:.4f}±{e['overall_absrel_std']:.4f} {e['overall_rmse']:7.3f} {e['overall_delta1']:6.3f} | "
            f"{e['shadow_absrel']:.4f}±{e['shadow_absrel_std']:.4f} {e['shadow_rmse']:7.3f} {e['shadow_delta1']:6.3f} | "
            f"{change:>8} | {trainable:>9} {ms:>7} {examples:>8} {budget:>7}"
        )
    return "\n".join(lines)


def format_visibility_table(summary, reference="base"):
    """Shadow pixels split by whether the surface was seen lit in the history; changes are relative to Base."""
    rows = [e for e in summary if e.get("shadow_seen_absrel") is not None]
    if not rows:
        return ""
    base = next((e for e in rows if e["model"] == reference and e["memory"] == "normal"), None)

    def change(e, key):
        return f"{100 * (e[key] / base[key] - 1):+.1f}%" if base and base.get(key) and e.get(key) is not None else "-"

    def value(e, key):
        return f"{e[key]:.4f}±{e[f'{key}_std']:.4f}" if e.get(key) is not None else "-"

    header = (f"{'model':8} {'memory':9} {'n':>2} | {'lit AbsRel':>15} {'vs base':>8} | {'seen-before':>15} {'vs base':>8} | "
              f"{'never-seen':>15} {'vs base':>8} | {'gap':>7}")
    seen = rows[0]["seen_share"]
    lines = [f"shadow pixels seen lit in the history: {100 * seen:.1f}% (the rest are never-seen)" if seen is not None else "",
             header, "-" * len(header)]
    for e in rows:
        keys = ("shadow_seen_absrel", "shadow_never_absrel")
        gap = "-"
        if base and all(e.get(k) is not None and base.get(k) for k in keys):
            gap = f"{100 * (e[keys[0]] / base[keys[0]] - e[keys[1]] / base[keys[1]]):+.1f}"
        lines.append(
            f"{e['model']:8} {e['memory']:9} {e['seeds']:>2} | "
            f"{value(e, 'lit_absrel'):>15} {change(e, 'lit_absrel'):>8} | "
            f"{value(e, keys[0]):>15} {change(e, keys[0]):>8} | "
            f"{value(e, keys[1]):>15} {change(e, keys[1]):>8} | {gap:>7}"
        )
    lines.append("gap = seen-before change minus never-seen change, in points; negative means memory helps more where history exists")
    return "\n".join(lines)


@torch.no_grad()
def save_figure(checkpoints, manifest, count, path, device):
    """RGB, seen-before / never-seen shadow labels, ground truth, then one prediction per checkpoint on a shared
    depth scale. Prefix a Base checkpoint with swap: to show the no-training history swap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    from scripts.evaluate import MemoryControl

    models = []
    for spec in checkpoints:
        swap = spec.startswith("swap:")
        checkpoint = torch.load(spec[5:] if swap else spec, map_location="cpu", weights_only=True)
        config = {**checkpoint["config"], "model": "swap"} if swap else checkpoint["config"]
        model = build_model(config).to(device)
        model.load_state_dict(checkpoint["model"])
        model.eval()
        models.append((config, model))
    reference = next((c for c, _ in models if c.get("history_source") == "other_sun"), models[-1][0])
    data = MemoryControl(dataset({**reference, "model": "meld_g"}, manifest), labels=True)
    scores = []
    for index in np.linspace(0, len(data) - 1, 4 * count).astype(int):
        sample = data[int(index)]
        scores.append((float(sample.get("seen", sample["shadow"]).float().mean()), int(index)))
    indices = sorted(index for _, index in sorted(scores, reverse=True)[:count])

    colours = ["#202020", "#e0e0e0", "#2c7fb8", "#d95f0e"]
    labels_map = ListedColormap(colours)
    names = {"base": "Base", "swap": "Swap-in", "meld_k": "MELD-K", "meld_g": "MELD-G"}
    columns = 3 + len(models)
    figure, axes = plt.subplots(len(indices), columns, figsize=(4 * columns, 4 * len(indices)), squeeze=False)
    for row, index in enumerate(indices):
        sample = data[index]
        batch = move({key: value[None] for key, value in sample.items()}, device)
        depth, valid, shadow = sample["depth"], sample["valid"], sample["valid"] & sample["shadow"]
        seen = sample.get("seen", torch.zeros_like(shadow))
        labels = valid.long()
        labels[seen] = 2
        labels[shadow & ~seen] = 3
        top = float(depth[valid].quantile(0.98)) if valid.any() else 30.0
        panels = [
            (sample["rgb"][-1].permute(1, 2, 0).numpy(), f"current RGB (window {index})", {}),
            (labels.numpy(), "visibility labels", {"cmap": labels_map, "vmin": 0, "vmax": 3, "interpolation": "nearest"}),
            (torch.where(valid, depth, torch.nan).numpy(), "ground truth (m)", {"cmap": "magma_r", "vmin": 0, "vmax": top}),
        ]
        for config, model in models:
            current = {**batch}
            if config["model"] == "base":
                current["features"] = batch["features"][:, -1:]
            pred = predict(model, current)[0].cpu()
            relative = (pred - depth).abs() / depth.clamp_min(1e-3)
            title = f"{names.get(config['model'], config['model'])}\nAbsRel {relative[valid].mean():.3f}"
            if shadow.any():
                title += f", shadow {relative[shadow].mean():.3f}"
            panels.append((pred.numpy(), title, {"cmap": "magma_r", "vmin": 0, "vmax": top}))
        for axis, (image, title, options) in zip(axes[row], panels):
            axis.imshow(image, **options)
            axis.set_title(title, fontsize=15)
            axis.axis("off")
    key = [Patch(color=c, label=n) for c, n in zip(colours, ("no depth / sky", "lit", "shadow, seen lit before", "shadow, never seen lit"))]
    figure.legend(handles=key, loc="upper center", ncol=4, fontsize=15, frameon=False)
    figure.tight_layout(rect=(0, 0, 0.96, 1 - 0.25 / len(indices)))
    bar = figure.colorbar(axes[0, 2].images[0], cax=figure.add_axes((0.965, 0.15, 0.008, 0.6)))
    bar.set_label("depth (m)", fontsize=14)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", nargs="+", required=True)
    parser.add_argument("--output")
    parser.add_argument("--checkpoints", nargs="+")
    parser.add_argument("--manifest")
    parser.add_argument("--figure")
    parser.add_argument("--figure-windows", type=int, default=3)
    args = parser.parse_args()
    rows = load_metrics(args.metrics)
    summary = summarise(rows)
    print(format_table(summary))
    visibility = format_visibility_table(summary)
    if visibility:
        print()
        print(visibility)
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps({"runs": rows, "summary": summary}, indent=2) + "\n")
    if args.figure:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        save_figure(args.checkpoints, args.manifest, args.figure_windows, args.figure, device)
        print("wrote", args.figure)


if __name__ == "__main__":
    main()
