import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from meld.features import pick_device
from scripts.evaluate import MemoryControl, load_model, use_history
from scripts.train import dataset, move

WRONG = 0.1


def add(store, name, mask, **values):
    total = store.setdefault(name, {"pixels": 0})
    total["pixels"] += int(mask.sum())
    for key, value in values.items():
        total[key] = total.get(key, 0.0) + value[mask].sum().item()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Wrong-paste rates and G+D weights on pasted pixels")
    parser.add_argument("--checkpoint", required=True, help="MELD-G+D checkpoint")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--history-from", required=True)
    parser.add_argument("--pose-noise", type=float, nargs=2, default=(0.0, 0.0), metavar=("METERS", "DEGREES"))
    parser.add_argument("--true-history", action="store_true")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    model, config, checkpoint = load_model(args.checkpoint)
    if config["model"] != "meld_gd":
        raise SystemExit("needs a MELD-G+D checkpoint")
    tolerance = use_history(config, args.history_from)
    device = torch.device(pick_device())
    model = model.to(device)
    data = MemoryControl(dataset(config, args.manifest), labels=True, tolerance=tolerance,
                         pose_noise=tuple(args.pose_noise), true_history=args.true_history)
    loader = DataLoader(data, batch_size=config["batch_size"], num_workers=config.get("num_workers", 2))
    totals = {}
    for batch in loader:
        batch = move(batch, device)
        extra = {key: batch[key] for key in ("history_depth", "history_valid") if key in batch}
        depth_g, depth_s, hit, weight = model.parts(batch["features"], batch["poses"], batch["intrinsics"], batch["rgb"], **extra)
        base = model.head(batch["features"][:, -1])
        fused = (1 - weight) * depth_g + weight * depth_s
        target = batch["depth"].clamp_min(1e-3)
        dark = batch["rgb"][:, -1].mean(dim=1) < model.lit_threshold
        pasted = hit & dark & batch["valid"]
        error = lambda d: (d - target).abs() / target
        wrong = error(depth_s) > WRONG
        values = {"swap": error(depth_s), "g": error(depth_g), "gd": error(fused), "base": error(base), "weight": weight}
        groups = {"all": pasted, "seen": pasted & batch["seen"], "never": pasted & batch["valid"] & batch["shadow"] & ~batch["seen"]}
        for name, mask in groups.items():
            add(totals, name, mask, wrong=wrong.float(), **values)
            add(totals, f"{name}_right", mask & ~wrong, **values)
            add(totals, f"{name}_wrong", mask & wrong, **values)
        add(totals, "dark", dark & batch["valid"], pasted=pasted.float())

    summary = {}
    for name, total in totals.items():
        n = max(total["pixels"], 1)
        summary[name] = {key: (value / n if key != "pixels" else value) for key, value in total.items()}
    summary.update({"checkpoint": args.checkpoint, "seed": checkpoint.get("seed"), "pose_noise": list(args.pose_noise),
                    "true_history": args.true_history, "wrong_threshold": WRONG, "windows": len(data)})
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k in ("all", "seen", "never", "dark")}, indent=1))


if __name__ == "__main__":
    main()
