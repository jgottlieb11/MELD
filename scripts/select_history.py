import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

from meld.data import SequenceDataset, cross_light_windows, image_tensor
from meld.features import pick_device
from meld.visibility import backward_matches
from scripts.evaluate import load_model


def entries_of(manifest):
    return [json.loads(line) for line in open(manifest) if line.strip()]


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="Pick the history frames whose lit pixels cover the most dark pixels")
    parser.add_argument("--checkpoint", required=True, help="Base checkpoint used to predict depth")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--targets-from", default="configs/eval.yaml",
                        help="score the same current frames as this history config, for a paired comparison")
    parser.add_argument("--history", type=int, default=8)
    parser.add_argument("--candidates", type=int, default=32)
    parser.add_argument("--max-distance", type=float, default=6.0)
    parser.add_argument("--max-heading", type=float, default=60.0)
    parser.add_argument("--min-sun-change", type=float, default=5.0)
    parser.add_argument("--min-lit", type=float, default=0.3, help="skip candidates with less of the image lit than this")
    parser.add_argument("--tolerance", type=float, default=0.1)
    parser.add_argument("--lit-threshold", type=float, default=0.1)
    parser.add_argument("--size", type=int, default=192, help="resolution for the coverage test")
    args = parser.parse_args()

    device = torch.device(pick_device())
    model, config, _ = load_model(args.checkpoint)
    model = model.to(device)
    entries = entries_of(args.manifest)
    limits = yaml.safe_load(open(args.targets_from))["cross_light"]
    targets, _ = cross_light_windows(entries, entries, args.history, **limits)
    targets = [window[-1] for window in targets.values()]
    pools, _ = cross_light_windows(entries, targets, args.candidates, args.max_distance, args.max_heading,
                                   args.min_sun_change, order=limits.get("order", "either"))
    data = SequenceDataset(args.manifest, 0, config["image_size"], current_only=True)
    scale = args.size / config["image_size"]

    def frame(item):
        rgb = image_tensor(data.path(item["rgb"]), args.size).to(device)
        features = data.load_features(item["features"]).to(device)
        return rgb.mean(dim=0), features

    records, added = [], []
    for target in tqdm(targets):
        window = pools[(target["sequence_id"], target["frame_index"])]
        poses, intrinsics = data.cameras(window)
        intrinsics[:, 0, 0] *= scale
        intrinsics[:, 1, 1] *= scale
        intrinsics[:, :2, 2] = (intrinsics[:, :2, 2] + 0.5) * scale - 0.5
        loaded = [frame(item) for item in window]
        brightness = torch.stack([b for b, _ in loaded])
        depth = model.head(torch.stack([f for _, f in loaded]))
        depth = torch.nn.functional.interpolate(depth[:, None], size=(args.size, args.size), mode="bilinear")[:, 0]
        lit = brightness >= args.lit_threshold
        candidates = lit[:-1].float().mean(dim=(1, 2)) >= args.min_lit
        hits, agree = backward_matches(depth[:-1], torch.ones_like(lit[:-1]), lit[:-1], poses.to(device),
                                       intrinsics.to(device), depth[-1], args.tolerance)
        cover = hits & agree & ~lit[-1] & candidates[:, None, None]
        covered = torch.zeros_like(lit[-1])
        chosen = []
        for _ in range(args.history):
            gain = (cover & ~covered).flatten(1).sum(dim=1)
            gain[chosen] = -1
            best = int(gain.argmax())
            if gain[best] <= 0:
                break
            chosen.append(best)
            covered |= cover[best]
        default = list(range(len(window) - 1))[::-1]
        chosen += [i for i in default if i not in chosen][: args.history - len(chosen)]
        chosen.sort()
        records.append({"current": [target["sequence_id"], target["frame_index"]],
                        "history": [[window[i]["sequence_id"], window[i]["frame_index"]] for i in chosen]})
        dark = int((~lit[-1]).sum())
        added.append(float(covered.sum()) / max(dark, 1))

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(records) + "\n")
    print(f"{len(records)} current frames, mean candidates {np.mean([len(pools[(t['sequence_id'], t['frame_index'])]) - 1 for t in targets]):.1f}, "
          f"predicted dark coverage {np.mean(added):.3f}")


if __name__ == "__main__":
    main()
