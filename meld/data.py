import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset


def image_tensor(path, size):
    image = np.asarray(Image.open(path).convert("RGB")).copy()
    tensor = torch.from_numpy(image).permute(2, 0, 1).float().div_(255)
    return F.interpolate(tensor[None], size=(size, size), mode="bilinear", align_corners=False)[0]


def depth_tensor(path, size, scale=1.0):
    values = np.asarray(Image.open(path)).copy()
    tensor = torch.from_numpy(values.astype("float32")) * scale
    return F.interpolate(tensor[None, None], size=(size, size), mode="nearest")[0, 0]


class SequenceDataset(Dataset):
    def __init__(self, manifest, history=8, image_size=384, max_depth=15.0):
        self.manifest = Path(manifest).resolve()
        self.root = Path.cwd()
        self.image_size = image_size
        self.max_depth = max_depth
        sequences = {}

        with self.manifest.open() as handle:
            for line in handle:
                if not line.strip():
                    continue
                entry = json.loads(line)
                sequences.setdefault(entry["sequence_id"], []).append(entry)

        self.windows = []
        for items in sequences.values():
            items.sort(key=lambda entry: entry["frame_index"])
            for index in range(history, len(items)):
                window = items[index - history:index + 1]
                indices = [item["frame_index"] for item in window]
                if all(b - a == 1 for a, b in zip(indices, indices[1:])):
                    self.windows.append(window)

        if not self.windows:
            raise ValueError(f"No continuous windows found in {manifest}")

    def __len__(self):
        return len(self.windows)

    def path(self, value):
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def load_features(self, path):
        path = self.path(path)
        if path.suffix == ".npy":
            value = torch.from_numpy(np.load(path))
        else:
            value = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(value, dict):
                value = value["features"]
        if value.ndim == 3:
            value = value.flatten(0, 1)
        return value.float()

    def __getitem__(self, index):
        window = self.windows[index]
        features = torch.stack([self.load_features(item["features"]) for item in window])
        rgb = torch.stack([image_tensor(self.path(item["rgb"]), self.image_size) for item in window])
        poses = torch.tensor([item["pose"] for item in window], dtype=torch.float32)
        camera_matrices = []
        for item in window:
            matrix = torch.tensor(item["intrinsics"], dtype=torch.float32)
            if "intrinsics_resolution" in item:
                width, height = item["intrinsics_resolution"]
            else:
                with Image.open(self.path(item["rgb"])) as image:
                    width, height = image.size
            matrix[0] *= self.image_size / width
            matrix[1] *= self.image_size / height
            camera_matrices.append(matrix)
        intrinsics = torch.stack(camera_matrices)

        target = window[-1]
        depth = depth_tensor(self.path(target["depth"]), self.image_size, target.get("depth_scale", 1.0))
        valid = torch.isfinite(depth) & (depth > 0.01) & (depth <= self.max_depth)
        invalid_value = target.get("invalid_depth_value")
        if invalid_value is not None:
            invalid = depth_tensor(self.path(target["depth"]), self.image_size)
            valid &= invalid != invalid_value

        if target.get("shadow"):
            shadow = depth_tensor(self.path(target["shadow"]), self.image_size) > 0
        else:
            shadow = torch.zeros_like(valid)

        return {
            "features": features,
            "rgb": rgb,
            "poses": poses,
            "intrinsics": intrinsics,
            "depth": depth,
            "valid": valid,
            "shadow": shadow,
        }
