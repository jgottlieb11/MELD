import argparse
import json
import time
from pathlib import Path

import torch

from meld.features import encode, load_encoder, pick_device
from meld.zero_shot import ZERO_SHOT
from scripts.evaluate import load_model, use_history
from scripts.qualitative import parse
from scripts.train import dataset, move, parameter_counts, predict

INPUTS = {"base": (), "meld_k": ("features",), "swap": ("features", "rgb"), "meld_g": ("features", "rgb"),
          "meld_gd": ("features", "rgb"), "meld_g_swap": ("features", "rgb")}


def timed(run, device, repeats):
    for _ in range(3):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize()
    start = time.time()
    for _ in range(repeats):
        run()
    if device.type == "cuda":
        torch.cuda.synchronize()
    return 1000 * (time.time() - start) / repeats


@torch.no_grad()
def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--history-from", required=True)
    parser.add_argument("--models", nargs="+", required=True, help="name=checkpoint or name=checkpoint:swap")
    parser.add_argument("--zero-shot", nargs="*", default=[])
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    device = torch.device(pick_device())
    rows = {}
    sample = None
    for spec in args.models:
        name, path, kind = parse(spec)
        model, config, checkpoint = load_model(path, kind)
        model = model.to(device)
        if sample is None:
            use_history(config, args.history_from)
            data = dataset({**config, "model": "swap"}, args.manifest)
            sample = move({key: value[None] for key, value in data[0].items()}, device)
        history = sample["features"].shape[1] - 1
        stored = {"features": sample["features"][0, 0].numel() * 2, "rgb": sample["rgb"][0, 0].numel()}
        rows[name] = {
            **(checkpoint.get("parameters") or parameter_counts(model)),
            "head_ms": timed(lambda: predict(model, sample), device, args.repeats),
            "memory_bytes": history * sum(stored[key] for key in INPUTS[config["model"]]),
        }

    encoder = load_encoder(device)
    frame = sample["rgb"][:, -1]
    encoder_ms = timed(lambda: encode(encoder, frame), device, args.repeats)
    encoder_parameters = sum(p.numel() for p in encoder.parameters())
    del encoder
    for row in rows.values():
        row["encoder_ms"] = encoder_ms
        row["encoder_parameters"] = encoder_parameters
        row["total_ms"] = encoder_ms + row["head_ms"]

    for name in args.zero_shot:
        model = ZERO_SHOT[name]().to(device).eval()
        rgb = sample["rgb"] if name == "vggt" else sample["rgb"][:, -1:]
        rows[name] = {"total": sum(p.numel() for p in model.parameters()),
                      "total_ms": timed(lambda: model(rgb=rgb), device, max(args.repeats // 5, 5))}
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if device.type == "cuda":
        for row in rows.values():
            row["gpu"] = torch.cuda.get_device_name()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(rows, indent=1) + "\n")
    print(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
