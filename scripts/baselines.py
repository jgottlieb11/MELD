import argparse
import json
from pathlib import Path

import yaml
from torch.utils.data import DataLoader

from meld.baselines import FlatGround, MeanDepth, fit
from scripts.evaluate import MemoryControl, evaluate
from scripts.train import dataset


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="the Base config, for manifests, depth range and windows")
    parser.add_argument("--output")
    parser.add_argument("--base-metrics", nargs="*", default=[], help="val_metrics*.json files of trained Base runs")
    parser.add_argument("--fit-batches", type=int)
    parser.add_argument("--manifest", help="score this manifest instead of the config's validation set")
    parser.add_argument("--history-from", help="take history_source and cross_light limits from this config")
    args = parser.parse_args(argv)
    config = yaml.safe_load(open(args.config))
    workers = config.get("num_workers", 2)
    size = config["image_size"]
    train = DataLoader(dataset(config, config["train_manifest"]), batch_size=config["batch_size"], shuffle=True, num_workers=workers)
    scored = dict(config)
    if args.history_from:
        other = yaml.safe_load(open(args.history_from))
        scored.update({key: other[key] for key in ("history", "history_source", "cross_light") if key in other})
    manifest = args.manifest or config["val_manifest"]
    val = DataLoader(MemoryControl(dataset(scored, manifest)), batch_size=config["batch_size"], num_workers=workers)
    height, depth_map = fit(train, size, args.fit_batches)
    print(f"fitted camera height above ground: {height:.3f} m")
    results = {"camera_height_m": height}
    for name, model in (("flat_ground", FlatGround(height, size, config.get("max_depth", 15.0))), ("mean_depth", MeanDepth(depth_map))):
        results[name] = evaluate(model.eval(), val, "cpu")
    for path in args.base_metrics:
        results[f"base:{Path(path).stem}"] = {key: json.load(open(path))[key] for key in ("overall", "shadow")}
    print(f"{'predictor':28s} {'AbsRel':>7s} {'RMSE m':>7s} {'d1':>6s} | {'shadow AbsRel':>13s} {'RMSE m':>7s} {'d1':>6s}")
    for name, value in results.items():
        if isinstance(value, dict):
            o, s = value["overall"], value["shadow"]
            shadow = f"{s['absrel']:13.4f} {s['rmse']:7.3f} {s['delta1']:6.3f}" if s["pixels"] else f"{'-':>13s}"
            print(f"{name:28s} {o['absrel']:7.4f} {o['rmse']:7.3f} {o['delta1']:6.3f} | {shadow}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
