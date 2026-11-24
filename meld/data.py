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


def read_pfm(path):
    with open(path, "rb") as handle:
        if handle.readline().strip() != b"Pf":
            raise ValueError(f"{path}: expected a single-channel 'Pf' PFM")
        dims = handle.readline().split()
        while len(dims) < 2:
            dims += handle.readline().split()
        width, height = int(dims[0]), int(dims[1])
        scale = float(handle.readline().strip())
        data = np.fromfile(handle, ("<" if scale < 0 else ">") + "f4", count=width * height)
    return data.reshape(height, width).astype(np.float32)


def load_depth(path):
    path = Path(path)
    if path.suffix.lower() == ".pfm":
        return read_pfm(path)
    if path.suffix == ".npz":
        with np.load(path) as archive:
            return archive["depth"]
    if path.suffix == ".npy":
        return np.load(path)
    return np.asarray(Image.open(path)).copy()


def depth_tensor(path, size, scale=1.0):
    values = load_depth(path)
    tensor = torch.from_numpy(values.astype("float32")) * scale
    return F.interpolate(tensor[None, None], size=(size, size), mode="nearest")[0, 0]


def scale_intrinsics(matrix, width, height, size):
    sx, sy = size / width, size / height
    matrix = matrix.clone()
    matrix[0] *= sx
    matrix[1] *= sy
    matrix[0, 2] += 0.5 * sx - 0.5
    matrix[1, 2] += 0.5 * sy - 0.5
    return matrix


REQUIRED_FIELDS = ("sequence_id", "frame_index", "rgb", "depth", "features", "pose", "intrinsics")


def validate_entry(entry, where="entry"):
    missing = [key for key in REQUIRED_FIELDS if key not in entry]
    if missing:
        raise ValueError(f"{where}: missing fields {missing}")
    if not isinstance(entry["frame_index"], int) or isinstance(entry["frame_index"], bool):
        raise ValueError(f"{where}: frame_index must be an integer")

    pose = np.asarray(entry["pose"], dtype=np.float64)
    if pose.shape != (4, 4) or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError(f"{where}: pose must be a 4x4 rigid transform with last row [0, 0, 0, 1]")
    rotation = pose[:3, :3]
    if not np.allclose(rotation @ rotation.T, np.eye(3), atol=1e-4) or np.linalg.det(rotation) < 0:
        raise ValueError(f"{where}: pose rotation must be orthonormal with determinant +1")

    matrix = np.asarray(entry["intrinsics"], dtype=np.float64)
    if matrix.shape != (3, 3) or not np.allclose(matrix[2], [0, 0, 1]) or matrix[0, 0] <= 0 or matrix[1, 1] <= 0:
        raise ValueError(f"{where}: intrinsics must be a 3x3 pinhole matrix with positive focal lengths")

    if "intrinsics_resolution" in entry:
        resolution = entry["intrinsics_resolution"]
        if len(resolution) != 2 or min(resolution) <= 0:
            raise ValueError(f"{where}: intrinsics_resolution must be [width, height]")
    if entry.get("depth_scale", 1.0) <= 0:
        raise ValueError(f"{where}: depth_scale must be positive")


class SequenceDataset(Dataset):

    def __init__(self, manifest, history=8, image_size=384, max_depth=15.0, current_only=False):
        self.manifest = Path(manifest).resolve()
        self.current_only = current_only
        self.root = Path.cwd()
        self.image_size = image_size
        self.max_depth = max_depth
        sequences = {}

        with self.manifest.open() as handle:
            for number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                entry = json.loads(line)
                validate_entry(entry, f"{manifest}:{number}")
                sequences.setdefault(entry["sequence_id"], []).append(entry)

        self.windows = []
        for sequence_id, items in sequences.items():
            items.sort(key=lambda entry: entry["frame_index"])
            indices = [item["frame_index"] for item in items]
            if len(set(indices)) != len(indices):
                raise ValueError(f"{manifest}: duplicate frame_index in sequence {sequence_id!r}")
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
        window = self.windows[index][-1:] if self.current_only else self.windows[index]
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
            camera_matrices.append(scale_intrinsics(matrix, width, height, self.image_size))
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
