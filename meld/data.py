import json
import re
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


def sun_vector(sun):
    elevation, azimuth = np.radians(sun["elevation_deg"]), np.radians(sun["azimuth_deg"])
    return np.array([np.cos(elevation) * np.cos(azimuth), np.cos(elevation) * np.sin(azimuth), np.sin(elevation)])


def capture_order(entry):
    """(drive, frame) within a terrain."""
    match = re.search(r"_d(\d+)", entry["sequence_id"])
    return (int(match[1]) if match else 0, entry["frame_index"])


HISTORY_ORDERS = ("fixed", "either", "any")


def earlier(candidate, target, order):
    """fixed: drive 0 is the earlier visit; either: the other drive is the earlier visit; any: no time limit.
    Within a drive, only earlier frames count unless order is any."""
    if order == "any":
        return True
    if order == "either" and candidate[0] != target[0]:
        return True
    if order not in HISTORY_ORDERS:
        raise ValueError(f"unknown order {order!r}")
    return candidate < target


def cross_light_windows(entries, targets, history, max_distance=2.0, max_heading=30.0, min_sun_change=5.0,
                        order="fixed", sun=None):
    """For each target, up to `history` nearest frames of the same terrain under a different sun, farthest first.
    sun="higher"/"lower" keeps only frames taken with the sun higher/lower in the sky than the target's."""
    if sun not in (None, "higher", "lower"):
        raise ValueError(f"unknown sun filter {sun!r}")
    by_terrain = {}
    for entry in entries:
        by_terrain.setdefault(entry["terrain"], []).append(entry)
    arrays = {}
    for terrain, pool in by_terrain.items():
        poses = np.array([e["pose"] for e in pool], dtype=np.float64)
        arrays[terrain] = (poses[:, :3, 3], poses[:, :3, 2], np.array([sun_vector(e["sun"]) for e in pool]),
                           np.array([e["sun"]["elevation_deg"] for e in pool]), [capture_order(e) for e in pool])
    windows, stats = {}, []
    for target in targets:
        pool = by_terrain[target["terrain"]]
        positions, forwards, suns, elevations, captured = arrays[target["terrain"]]
        pose = np.asarray(target["pose"])
        distance = np.linalg.norm(positions - pose[:3, 3], axis=1)
        heading = np.degrees(np.arccos(np.clip(forwards @ pose[:3, 2], -1, 1)))
        sun_change = np.degrees(np.arccos(np.clip(suns @ sun_vector(target["sun"]), -1, 1)))
        rise = elevations - target["sun"]["elevation_deg"]
        keep = (distance < max_distance) & (heading < max_heading) & (sun_change >= min_sun_change)
        if sun == "higher":
            keep &= rise > 0
        elif sun == "lower":
            keep &= rise < 0
        when = capture_order(target)
        keep &= np.array([earlier(c, when, order) for c in captured])
        keep = np.flatnonzero(keep)
        if not len(keep):
            continue
        nearest = keep[np.argsort(distance[keep], kind="stable")][:history][::-1]
        windows[(target["sequence_id"], target["frame_index"])] = [pool[i] for i in nearest] + [target]
        stats.append((len(nearest), float(np.median(distance[nearest])), float(np.median(sun_change[nearest])),
                      float(np.median(rise[nearest]))))
    return windows, stats


def window_stats(window):
    *history, target = window
    pose = np.asarray(target["pose"])
    distance = [np.linalg.norm(np.asarray(e["pose"])[:3, 3] - pose[:3, 3]) for e in history]
    if not all(e.get("sun") for e in window):
        return len(history), float(np.median(distance)), 0.0, 0.0
    sun = sun_vector(target["sun"])
    change = [np.degrees(np.arccos(np.clip(sun_vector(e["sun"]) @ sun, -1, 1))) for e in history]
    rise = [e["sun"]["elevation_deg"] - target["sun"]["elevation_deg"] for e in history]
    return len(history), float(np.median(distance)), float(np.median(change)), float(np.median(rise))


def read_history_file(path, entries, history):
    lookup = {(e["sequence_id"], e["frame_index"]): e for e in entries}
    windows = []
    for record in json.loads(Path(path).read_text()):
        frames = [lookup[tuple(key)] for key in record["history"]][-history:]
        if frames:
            windows.append([frames[0]] * (history - len(frames)) + frames + [lookup[tuple(record["current"])]])
    return windows


class SequenceDataset(Dataset):

    def __init__(
        self, manifest, history=8, image_size=384, max_depth=15.0, current_only=False, history_rgb=True, spacing=1,
        history_source="previous", cross_light=None, history_file=None, features_suffix=None, load_features=True
    ):
        self.manifest = Path(manifest).resolve()
        self.current_only = current_only
        self.history_rgb = history_rgb
        self.root = Path.cwd()
        self.image_size = image_size
        self.max_depth = max_depth
        self.features_suffix = features_suffix
        self.with_features = load_features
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
            by_index = {item["frame_index"]: item for item in items}
            for item in items:
                wanted = [item["frame_index"] - (history - k) * spacing for k in range(history + 1)]
                if all(index in by_index for index in wanted):
                    self.windows.append([by_index[index] for index in wanted])

        if history_file:
            entries = [entry for items in sequences.values() for entry in items]
            self.windows = read_history_file(history_file, entries, history)
            self.cross_light_stats = [window_stats(window) for window in self.windows]
            if not self.windows:
                raise ValueError(f"No windows in {history_file}")
            return
        if not self.windows and history_source == "previous":
            raise ValueError(f"No continuous windows found in {manifest}")
        if history_source == "other_sun":
            entries = [entry for items in sequences.values() for entry in items]
            if not all(entry.get("sun") and "terrain" in entry for entry in entries):
                raise ValueError(f"{manifest}: other_sun history needs sun and terrain fields")
            found, self.cross_light_stats = cross_light_windows(entries, entries, history, **(cross_light or {}))
            # pad short histories by repeating the farthest frame so batches stack
            self.windows = [[window[0]] * (history + 1 - len(window)) + window for window in found.values()]
            if not self.windows:
                raise ValueError(f"No other-sun history found in {manifest}")
        elif history_source != "previous":
            raise ValueError(f"unknown history_source {history_source!r}")

    def __len__(self):
        return len(self.windows)

    def path(self, value):
        path = Path(value)
        return path if path.is_absolute() else self.root / path

    def load_features(self, path):
        if self.features_suffix:
            path = str(path).replace("_features.npy", self.features_suffix)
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

    def depth_maps(self, item):
        depth = depth_tensor(self.path(item["depth"]), self.image_size, item.get("depth_scale", 1.0))
        valid = torch.isfinite(depth) & (depth > 0.01) & (depth <= self.max_depth)
        invalid_value = item.get("invalid_depth_value")
        if invalid_value is not None:
            invalid = depth_tensor(self.path(item["depth"]), self.image_size)
            valid &= invalid != invalid_value
        if item.get("shadow"):
            shadow = depth_tensor(self.path(item["shadow"]), self.image_size) > 0
        else:
            shadow = torch.zeros_like(valid)
        return depth, valid, shadow

    def cameras(self, window):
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
        return poses, torch.stack(camera_matrices)

    def __getitem__(self, index):
        window = self.windows[index][-1:] if self.current_only else self.windows[index]
        if self.with_features:
            features = torch.stack([self.load_features(item["features"]) for item in window])
        else:
            features = torch.zeros(len(window), 1, 1)
        rgb_items = window if self.history_rgb else window[-1:]
        rgb = torch.stack([image_tensor(self.path(item["rgb"]), self.image_size) for item in rgb_items])
        poses, intrinsics = self.cameras(window)

        depth, valid, shadow = self.depth_maps(window[-1])
        return {
            "features": features,
            "rgb": rgb,
            "poses": poses,
            "intrinsics": intrinsics,
            "depth": depth,
            "valid": valid,
            "shadow": shadow,
        }
