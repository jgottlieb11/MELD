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


def move(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    error = 0.0
    pixels = 0
    for batch in loader:
        batch = move(batch, device)
        prediction = predict(model, batch)
        count = int(batch["valid"].sum().item())
        if count:
            error += silog(prediction, batch["depth"], batch["valid"], batch["shadow"]).item() * count
            pixels += count
    model.train()
    return error / max(pixels, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()

    with open(args.config) as handle:
        config = yaml.safe_load(handle)
    steps = args.steps or config["steps"]
    seed = args.seed if args.seed is not None else config["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_data = SequenceDataset(config["train_manifest"], config["history"], config["image_size"])
    val_data = SequenceDataset(config["val_manifest"], config["history"], config["image_size"])
    train_loader = DataLoader(train_data, batch_size=config["batch_size"], shuffle=True, num_workers=2)
    val_loader = DataLoader(val_data, batch_size=config["batch_size"], num_workers=2)
    model = build_model(config).to(device)

    if config.get("base_checkpoint"):
        base_checkpoint = config["base_checkpoint"].format(seed=seed)
        checkpoint = torch.load(base_checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["model"], strict=False)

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
        loss = silog(prediction, batch["depth"], batch["valid"], batch["shadow"])
        loss.backward()
        optimizer.step()

        if step % config["validate_every"] == 0 or step == steps:
            score = validate(model, val_loader, device)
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
