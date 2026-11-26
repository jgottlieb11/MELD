import argparse
import json

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset

from meld.models import build_model
from scripts.evaluate import MemoryControl
from scripts.train import dataset, move, predict


def load(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["config"]).to(device)
    model.load_state_dict(checkpoint["model"])
    return model.eval(), checkpoint["config"]


@torch.no_grad()
def differences(model, base, loader, device):
    largest = 0.0
    relative = []
    for batch in loader:
        batch = move(batch, device)
        reference = base.head(batch["features"][:, -1])
        prediction = predict(model, batch)
        largest = max(largest, (prediction - reference).abs().max().item())
        relative.append(((prediction - reference).abs() / reference).mean().item())
    return {"max_abs_m": largest, "mean_rel": float(np.mean(relative))}


def loader_for(config, manifest, indices, mode):
    data = MemoryControl(dataset(config, manifest), mode)
    return DataLoader(Subset(data, indices), batch_size=8, num_workers=config.get("num_workers", 2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--configs", nargs="*", default=[])
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument("--windows", type=int, default=64)
    parser.add_argument("--tolerance", type=float, default=1e-4)
    parser.add_argument("--output")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base, _ = load(args.base, device)
    base_state = torch.load(args.base, map_location="cpu", weights_only=True)["model"]

    results = {}
    for path in args.configs:
        with open(path) as handle:
            config = yaml.safe_load(handle)
        model = build_model(config).to(device)
        model.load_state_dict(base_state, strict=False)
        model.eval()
        data = dataset(config, args.manifest)
        indices = np.linspace(0, len(data) - 1, min(args.windows, len(data))).astype(int).tolist()
        results[f"{config['model']} untrained, memory on"] = differences(model, base, loader_for(config, args.manifest, indices, "normal"), device)
    for path in args.checkpoints:
        model, config = load(path, device)
        data = dataset(config, args.manifest)
        indices = np.linspace(0, len(data) - 1, min(args.windows, len(data))).astype(int).tolist()
        for mode in ("off", "normal"):
            results[f"{config['model']} trained, memory {mode}"] = differences(model, base, loader_for(config, args.manifest, indices, mode), device)

    failed = []
    for name, value in results.items():
        must_match = "untrained" in name or "memory off" in name
        status = ("ok" if value["max_abs_m"] <= args.tolerance else "FAIL") if must_match else "should differ"
        if must_match and status == "FAIL":
            failed.append(name)
        print(f"{name:32} max |pred - base| {value['max_abs_m']:.2e} m   mean rel {value['mean_rel']:.2e}   {status}")
    if args.output:
        with open(args.output, "w") as handle:
            json.dump(results, handle, indent=2)
    if failed:
        raise SystemExit(f"do not match Base: {failed}")


if __name__ == "__main__":
    main()
