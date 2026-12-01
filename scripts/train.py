import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, Subset
from tqdm import trange

from meld.data import SequenceDataset
from meld.losses import silog
from meld.models import build_model


def predict(model, batch):
    return model(
        batch["features"],
        poses=batch["poses"],
        intrinsics=batch["intrinsics"],
        rgb=batch["rgb"],
    )


def dataset(config, manifest):
    return SequenceDataset(
        manifest,
        config["history"],
        config["image_size"],
        max_depth=config.get("max_depth", 15.0),
        current_only=config["model"] == "base",
        history_rgb=config["model"] in ("meld_g", "swap"),
        spacing=config.get("history_spacing", 1),
        history_source=config.get("history_source", "previous"),
        cross_light=config.get("cross_light"),
    )


def parameter_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    head = sum(p.numel() for p in model.head.parameters())
    return {"total": total, "trainable": trainable, "head": head, "memory": total - head}


def move(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def validate(model, loader, device, shadow_weight=1.0):
    model.eval()
    error = 0.0
    pixels = 0
    for batch in loader:
        batch = move(batch, device)
        prediction = predict(model, batch)
        count = int(batch["valid"].sum().item())
        if count:
            error += silog(prediction, batch["depth"], batch["valid"], batch["shadow"], shadow_weight).item() * count
            pixels += count
    model.train()
    return error / max(pixels, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--validate-every", type=int)
    args = parser.parse_args()

    with open(args.config) as handle:
        config = yaml.safe_load(handle)
    steps = args.steps or config["steps"]
    if args.validate_every:
        config["validate_every"] = args.validate_every
    seed = args.seed if args.seed is not None else config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for key in ("train_manifest", "val_manifest"):
        if Path(config[key]).name == "test.jsonl":
            raise SystemExit(f"{key} is the reserved test split: {config[key]}")
    train_data = dataset(config, config["train_manifest"])
    val_data = dataset(config, config["val_manifest"])
    workers = config.get("num_workers", 2)
    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True, num_workers=workers)
    stride = config.get("val_stride", 1)
    val_subset = Subset(val_data, range(0, len(val_data), stride)) if stride > 1 else val_data
    val_loader = DataLoader(val_subset, batch_size=config["batch_size"], num_workers=workers)
    print(f"{len(train_data)} training and {len(val_data)} validation windows ({len(val_subset)} used during training)", flush=True)
    model = build_model(config).to(device)

    if config.get("base_checkpoint"):
        base_checkpoint = config["base_checkpoint"].format(seed=seed)
        checkpoint = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
        result = model.load_state_dict(checkpoint["model"], strict=False)
        missing_head = [key for key in result.missing_keys if key.startswith("head.")]
        if missing_head or result.unexpected_keys:
            raise RuntimeError(
                f"{base_checkpoint} does not match the model: missing {missing_head}, "
                f"unexpected {result.unexpected_keys}"
            )

    if config.get("freeze_head"):
        model.head.requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"])
    output = Path(config["output_dir"]) / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "history.jsonl").unlink(missing_ok=True)
    counts = parameter_counts(model)
    print("parameters", counts, flush=True)
    started = time.time()
    train_seconds = 0.0
    best = float("inf")
    if config.get("base_checkpoint"):
        start = {"step": 0, "examples": 0, "val_silog": validate(model, val_loader, device, config.get("shadow_weight", 1.0))}
        with (output / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(start) + "\n")
        print(start, flush=True)
    iterator = iter(train_loader)

    for step in trange(1, steps + 1, desc=config["model"]):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)

        tick = time.time()
        batch = move(batch, device)
        optimizer.zero_grad(set_to_none=True)
        prediction = predict(model, batch)
        loss = silog(prediction, batch["depth"], batch["valid"], batch["shadow"], config.get("shadow_weight", 1.0))
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds += time.time() - tick

        if step % config["validate_every"] == 0 or step == steps:
            score = validate(model, val_loader, device, config.get("shadow_weight", 1.0))
            record = {
                "step": step,
                "examples": step * config["batch_size"],
                "train_silog": loss.item(),
                "val_silog": score,
                "elapsed_s": round(time.time() - started, 1),
                "train_step_s": round(train_seconds / step, 4),
            }
            with (output / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            checkpoint = {"model": model.state_dict(), "config": config, "step": step, "seed": seed, "parameters": counts}
            torch.save(checkpoint, output / "last.pt")
            if score < best:
                best = score
                torch.save(checkpoint, output / "best.pt")
            print(record, flush=True)


if __name__ == "__main__":
    main()
