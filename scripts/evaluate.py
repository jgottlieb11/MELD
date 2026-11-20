import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from meld.data import SequenceDataset
from meld.models import build_model


@torch.no_grad()
def evaluate(model, loader, device):
    totals = {name: {"relative": 0.0, "square": 0.0, "delta1": 0, "pixels": 0} for name in ("overall", "shadow")}
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        pred = model(batch["features"], poses=batch["poses"], intrinsics=batch["intrinsics"], rgb=batch["rgb"])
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output")
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    dataset = SequenceDataset(args.manifest, config["history"], config["image_size"])
    loader = DataLoader(dataset, batch_size=config["batch_size"], num_workers=2)
    results = evaluate(model, loader, device)
    print(json.dumps(results, indent=2))
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
