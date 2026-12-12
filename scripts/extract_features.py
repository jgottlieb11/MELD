import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from meld.data import image_tensor
from meld.features import DINOV2_SIZE, encode, encode_dinov2, load_dinov2, load_encoder, pick_device


class Frames(Dataset):
    def __init__(self, items, size):
        self.items, self.size = items, size

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        rgb, _ = self.items[index]
        return image_tensor(rgb, self.size), index


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("manifests", nargs="+", type=Path)
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--encoder", choices=("vjepa", "dinov2"), default="vjepa")
    args = parser.parse_args(argv)
    if args.encoder == "dinov2":
        args.image_size = DINOV2_SIZE

    items = {}
    for manifest in args.manifests:
        for line in manifest.open():
            if line.strip():
                entry = json.loads(line)
                path = entry["features"]
                if args.encoder == "dinov2":
                    path = path.replace("_features.npy", "_dinov2.npy")
                items[path] = entry["rgb"]
    todo = [(rgb, path) for path, rgb in items.items() if args.overwrite or not Path(path).exists()]
    print(f"{len(items)} frames, {len(todo)} to encode")
    if not todo:
        return

    device = pick_device()
    model = load_dinov2(device) if args.encoder == "dinov2" else load_encoder(device)
    run = encode_dinov2 if args.encoder == "dinov2" else encode
    loader = DataLoader(Frames(todo, args.image_size), batch_size=args.batch_size, num_workers=args.workers)
    for rgb, indices in tqdm(loader):
        tokens = run(model, rgb.to(device))
        tokens = tokens.float().cpu().numpy().astype(np.float16)
        for array, index in zip(tokens, indices.tolist()):
            path = Path(todo[index][1])
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, array)
    print("tokens per frame:", tokens.shape[1:], "dtype float16")


if __name__ == "__main__":
    main()
