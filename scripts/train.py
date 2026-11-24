import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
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
    )


def move(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def validate(model, loader, device, shadow_weight=2.0):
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

    train_data = dataset(config, config["train_manifest"])
    val_data = dataset(config, config["val_manifest"])
    workers = config.get("num_workers", 2)
    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True, num_workers=workers)
    val_loader = DataLoader(val_data, batch_size=config["batch_size"], num_workers=workers)
    print(f"{len(train_data)} training and {len(val_data)} validation windows", flush=True)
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

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    output = Path(config["output_dir"]) / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    iterator = iter(train_loader)

    for step in trange(1, steps + 1, desc=config["model"]):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)

        batch = move(batch, device)
        optimizer.zero_grad(set_to_none=True)
        prediction = predict(model, batch)
        loss = silog(prediction, batch["depth"], batch["valid"], batch["shadow"], config.get("shadow_weight", 2.0))
        loss.backward()
        optimizer.step()

        if step % config["validate_every"] == 0 or step == steps:
            score = validate(model, val_loader, device, config.get("shadow_weight", 2.0))
            record = {"step": step, "train_silog": loss.item(), "val_silog": score}
            with (output / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            checkpoint = {"model": model.state_dict(), "config": config, "step": step, "seed": seed}
            torch.save(checkpoint, output / "last.pt")
            if score < best:
                best = score
                torch.save(checkpoint, output / "best.pt")
            print(record, flush=True)


if __name__ == "__main__":
    main()
