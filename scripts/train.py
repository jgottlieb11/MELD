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

from meld.augment import darken, generator
from meld.data import SequenceDataset
from meld.features import encode, load_encoder, pick_device
from meld.losses import silog
from meld.models import IMAGE_MODELS, build_model

MEMORY_RGB = ("meld_g", "meld_gd", "meld_g_swap", "swap") + tuple(f"{name}_swap" for name in IMAGE_MODELS)


def predict(model, batch):
    extra = {key: batch[key] for key in ("history_depth", "history_valid") if key in batch}
    return model(
        batch["features"],
        poses=batch["poses"],
        intrinsics=batch["intrinsics"],
        rgb=batch["rgb"],
        **extra,
    )


def dataset(config, manifest):
    model = config["model"]
    image = model.removesuffix("_swap") in IMAGE_MODELS
    return SequenceDataset(
        manifest,
        config["history"],
        config["image_size"],
        max_depth=config.get("max_depth", 15.0),
        current_only=model in ("base",) + IMAGE_MODELS,
        history_rgb=model in MEMORY_RGB or config.get("lit_only", False),
        spacing=config.get("history_spacing", 1),
        history_source=config.get("history_source", "previous"),
        cross_light=config.get("cross_light"),
        history_file=config.get("history_file"),
        features_suffix=config.get("features_suffix"),
        load_features=not image,
    )


def parameter_counts(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    head = sum(p.numel() for p in model.head.parameters()) if hasattr(model, "head") else total
    return {"total": total, "trainable": trainable, "head": head, "memory": total - head}


def move(batch, device):
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def validate(model, loader, device, shadow_weight=1.0, variance_weight=0.85):
    model.eval()
    error = 0.0
    pixels = 0
    totals = {name: [0.0, 0] for name in ("absrel", "shadow_absrel", "lit_absrel")}
    for batch in loader:
        batch = move(batch, device)
        prediction = predict(model, batch)
        valid, shadow, target = batch["valid"], batch["shadow"], batch["depth"]
        count = int(valid.sum().item())
        if count:
            error += silog(prediction, target, valid, shadow, shadow_weight, variance_weight).item() * count
            pixels += count
        relative = (prediction - target).abs() / target.clamp_min(1e-3)
        for name, mask in (("absrel", valid), ("shadow_absrel", valid & shadow), ("lit_absrel", valid & ~shadow)):
            totals[name][0] += relative[mask].sum().item()
            totals[name][1] += int(mask.sum().item())
    model.train()
    scores = {"val_silog": error / max(pixels, 1)}
    scores.update({f"val_{name}": total / max(count, 1) for name, (total, count) in totals.items()})
    return scores


def augment(encoder, batch, rng, options):
    rgb, shadow, changed = darken(batch["rgb"][:, -1], batch["shadow"], rng, **options)
    if changed.any():
        features = batch["features"].clone()
        features[changed.to(features.device), -1] = encode(encoder, rgb[changed.to(rgb.device)]).float()
        batch = {**batch, "features": features}
    return {**batch, "shadow": shadow}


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
    device = torch.device(pick_device())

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

    loss_weights = (config.get("shadow_weight", 1.0), config.get("silog_lambda", 0.85))
    if config.get("freeze_head"):
        model.head.requires_grad_(False)
    for name in config.get("freeze", []):
        getattr(model, name).requires_grad_(False)
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=config["learning_rate"])
    output = Path(config["output_dir"]) / f"seed_{seed}"
    output.mkdir(parents=True, exist_ok=True)
    (output / "history.jsonl").unlink(missing_ok=True)
    counts = parameter_counts(model)
    print("parameters", counts, flush=True)
    started = time.time()
    train_seconds = 0.0
    select = config.get("select", "val_silog")
    patience = config.get("patience")
    best, best_step, waited = float("inf"), 0, 0
    if config.get("base_checkpoint"):
        start = {"step": 0, "examples": 0, **validate(model, val_loader, device, *loss_weights)}
        with (output / "history.jsonl").open("a") as handle:
            handle.write(json.dumps(start) + "\n")
        print(start, flush=True)
        best = start[select]
        checkpoint = {"model": model.state_dict(), "config": config, "step": 0, "seed": seed, "parameters": counts}
        torch.save(checkpoint, output / "best.pt")
    encoder, rng = None, generator(seed)
    if config.get("augment"):
        encoder = load_encoder(device)
    iterator = iter(train_loader)

    for step in trange(1, steps + 1, desc=config["model"]):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)

        tick = time.time()
        batch = move(batch, device)
        if encoder is not None:
            batch = augment(encoder, batch, rng, config["augment"])
        optimizer.zero_grad(set_to_none=True)
        prediction = predict(model, batch)
        loss = silog(prediction, batch["depth"], batch["valid"], batch["shadow"], *loss_weights)
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize()
        train_seconds += time.time() - tick

        if step % config["validate_every"] == 0 or step == steps:
            scores = validate(model, val_loader, device, *loss_weights)
            record = {
                "step": step,
                "examples": step * config["batch_size"],
                "train_silog": loss.item(),
                **scores,
                "elapsed_s": round(time.time() - started, 1),
                "train_step_s": round(train_seconds / step, 4),
            }
            with (output / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            checkpoint = {"model": model.state_dict(), "config": config, "step": step, "seed": seed, "parameters": counts}
            torch.save(checkpoint, output / "last.pt")
            if scores[select] < best:
                best, best_step, waited = scores[select], step, 0
                torch.save(checkpoint, output / "best.pt")
            else:
                waited += 1
            print(record, flush=True)
            if patience and waited >= patience:
                print(f"no better {select} for {patience} validations, stopping", flush=True)
                break

    summary = {"select": select, "best": best, "best_step": best_step, "last_step": step,
               "minutes": round((time.time() - started) / 60, 1)}
    (output / "done.json").write_text(json.dumps(summary, indent=1))
    print(summary, flush=True)


if __name__ == "__main__":
    main()
