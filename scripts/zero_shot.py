import argparse
import json
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from meld.features import pick_device
from meld.zero_shot import ZERO_SHOT
from scripts.evaluate import MemoryControl, evaluate
from scripts.train import dataset


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(ZERO_SHOT), required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output")
    parser.add_argument("--history-from", help="take history_source and cross_light limits from this config")
    parser.add_argument("--history-source", choices=("previous", "other_sun"))
    parser.add_argument("--history", type=int)
    parser.add_argument("--max-depth", type=float, default=30.0)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--no-labels", action="store_true")
    args = parser.parse_args(argv)

    config = {"model": "swap" if args.model == "vggt" else "base", "history": 8, "image_size": 384,
              "max_depth": args.max_depth, "history_source": "previous"}
    tolerance = 0.05
    if args.history_from:
        other = yaml.safe_load(Path(args.history_from).read_text())
        config.update({key: other[key] for key in ("history", "history_source", "cross_light") if key in other})
        tolerance = other.get("label_tolerance", tolerance)
    if args.history_source:
        config["history_source"] = args.history_source
    if args.history is not None:
        config["history"] = args.history
        if args.history == 0:
            config["history_source"] = "previous"

    device = torch.device(pick_device())
    model = ZERO_SHOT[args.model]().to(device).eval()
    data = MemoryControl(dataset(config, args.manifest), labels=not args.no_labels, tolerance=tolerance)
    loader = DataLoader(data, batch_size=args.batch_size, num_workers=4)
    results = evaluate(model, loader, device)
    results.update({"model": args.model, "memory": "normal", "history_source": config["history_source"],
                    "windows": len(data), "manifest": args.manifest, "max_depth_m": args.max_depth,
                    "label_tolerance": None if args.no_labels else tolerance})
    summary = {key: results[key] for key in ("overall", "shadow", "lit", "overall_scaled")}
    print(json.dumps(summary, indent=1))
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
