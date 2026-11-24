import json
import math
import re
import tarfile
from pathlib import Path

import numpy as np

DRIVE_NAME = re.compile(r"^(?P<world>s(?P<seed>\d+)_w(?P<index>\d+))_d(?P<drive>\d+)$")


def read_meta(meta_tar):
    shards, environment, heightmaps = {}, None, []
    with tarfile.open(meta_tar) as tar:
        for member in tar:
            path = Path(member.name)
            if member.isfile() and path.parent.name == "_done":
                data = json.loads(tar.extractfile(member).read())
                if path.stem == "environment":
                    environment = data
                else:
                    shards[path.stem] = data
            elif member.isfile() and path.parent.name == "_heightmaps":
                heightmaps.append(member.name)
    return {"shards": shards, "environment": environment, "heightmaps": sorted(heightmaps)}


def shard_of(world):
    return world.split("_")[0]


def extract_worlds(source, worlds, destination):
    source, destination = Path(source), Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    todo = {world for world in worlds if not (destination / f"{world}.done").exists()}
    for shard in sorted({shard_of(world) for world in todo}):
        with tarfile.open(source / f"{shard}.tar") as tar:
            for member in tar:
                match = DRIVE_NAME.match(Path(member.name).parts[0])
                if match and match["world"] in todo:
                    tar.extract(member, destination, filter="data")
        for world in todo:
            if shard_of(world) == shard and list(destination.glob(f"{world}_d*/meta.json")):
                (destination / f"{world}.done").touch()
    drives = {p.parent.name: p.parent for world in worlds for p in destination.glob(f"{world}_d*/meta.json")}
    missing = set(worlds) - {DRIVE_NAME.match(name)["world"] for name in drives}
    if missing:
        raise FileNotFoundError(f"no drives found for {sorted(missing)} in {source}")
    return dict(sorted(drives.items()))


def leg_of(meta, frame):
    start = 0
    for number, leg in enumerate(meta["plan"]["legs"]):
        if frame < start + leg["n"]:
            return number, {"elevation_deg": leg["sun_elev_deg"], "azimuth_deg": leg["sun_az_deg"]}
        start += leg["n"]
    raise IndexError(f"frame {frame} beyond the plan's {start} frames")


def drive_entries(folder):
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    poses = np.load(folder / "poses.npy")
    match = DRIVE_NAME.match(folder.name)
    frames = sorted(int(p.stem) for p in (folder / "rgb").glob("*.png"))
    if len(poses) != meta["n_frames"] or len(frames) != meta["n_frames"]:
        raise ValueError(f"{folder.name}: meta n_frames {meta['n_frames']}, poses {len(poses)}, rgb files {len(frames)}")
    with np.load(folder / "frames.npz") as table:
        valid = table["valid_frame"] if "valid_frame" in table else np.ones(len(frames), bool)
    entries = []
    for frame in frames:
        if not valid[frame]:
            continue
        name = f"{frame:06d}.png"
        leg, sun = leg_of(meta, frame)
        entry = {
            "world": match["world"],
            "drive": int(match["drive"]),
            "frame_index": frame,
            "rgb": str(folder / "rgb" / name),
            "depth": str(folder / "depth" / name),
            "depth_scale": 0.001,
            "invalid_depth_value": 0,
            "pose": poses[frame].tolist(),
            "intrinsics": meta["K"],
            "intrinsics_resolution": [meta["width"], meta["height"]],
            "leg": leg,
            "sun": sun,
        }
        if (folder / "shadow" / name).exists():
            entry["shadow"] = str(folder / "shadow" / name)
        entries.append(entry)
    return entries


def temporal_gaps(entries, max_step_m=1.0, max_turn_deg=20.0, max_sun_change_deg=0.5):
    sequences = {}
    for entry in entries:
        sequences.setdefault(entry["sequence_id"], []).append(entry)
    gaps = []
    for sequence_id, items in sequences.items():
        items = sorted(items, key=lambda entry: entry["frame_index"])
        for previous, current in zip(items, items[1:]):
            a, b = np.asarray(previous["pose"]), np.asarray(current["pose"])
            step = float(np.linalg.norm(b[:3, 3] - a[:3, 3]))
            cosine = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2
            turn = math.degrees(math.acos(min(1.0, max(-1.0, cosine))))
            sun = max(
                abs(previous["sun"]["elevation_deg"] - current["sun"]["elevation_deg"]),
                abs((previous["sun"]["azimuth_deg"] - current["sun"]["azimuth_deg"] + 180) % 360 - 180),
            )
            if step > max_step_m:
                gaps.append((sequence_id, current["frame_index"], f"camera moved {step:.2f} m"))
            elif turn > max_turn_deg:
                gaps.append((sequence_id, current["frame_index"], f"camera turned {turn:.1f} deg"))
            elif sun > max_sun_change_deg:
                gaps.append((sequence_id, current["frame_index"], f"sun moved {sun:.1f} deg"))
    return gaps


def _heading(pose):
    forward = np.asarray(pose)[:3, 2]
    return math.degrees(math.atan2(forward[1], forward[0]))


def drive_summary(entries):
    entries = sorted(entries, key=lambda entry: entry["frame_index"])
    indices = [entry["frame_index"] for entry in entries]
    positions = np.array([np.asarray(entry["pose"])[:3, 3] for entry in entries])
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=1) if len(entries) > 1 else np.zeros(1)
    turns = [abs((_heading(b["pose"]) - _heading(a["pose"]) + 180) % 360 - 180) for a, b in zip(entries, entries[1:])]
    suns = [(entry["sun"]["elevation_deg"], entry["sun"]["azimuth_deg"]) for entry in entries if entry.get("sun")]
    return {
        "frames": len(entries),
        "first_index": indices[0],
        "last_index": indices[-1],
        "missing_indices": indices[-1] - indices[0] + 1 - len(set(indices)),
        "duplicate_indices": len(indices) - len(set(indices)),
        "path_length_m": float(steps.sum()),
        "step_median_m": float(np.median(steps)),
        "step_max_m": float(steps.max()),
        "turn_max_deg": float(max(turns, default=0.0)),
        "sun_elevation_range_deg": float(np.ptp([s[0] for s in suns])) if suns else None,
        "sun_azimuth_range_deg": float(np.ptp([s[1] for s in suns])) if suns else None,
        "sun_first": suns[0] if suns else None,
        "legs": len({entry.get("leg", 0) for entry in entries}),
        "leg_boundary_jumps_m": [float(steps[i - 1]) for i in range(1, len(entries))
                                 if entries[i].get("leg") != entries[i - 1].get("leg")],
        "with_shadow_mask": sum("shadow" in entry for entry in entries),
    }


def compare_drives(first, second, pairs=10, max_distance_m=2.0, max_heading_deg=60.0):
    from scripts.check_reprojection import pair_errors

    a = sorted(first, key=lambda entry: entry["frame_index"])
    b = sorted(second, key=lambda entry: entry["frame_index"])
    pa = np.array([np.asarray(e["pose"])[:3, 3] for e in a])
    pb = np.array([np.asarray(e["pose"])[:3, 3] for e in b])
    distance = np.linalg.norm(pa[:, None] - pb[None], axis=2)
    heading = np.array([[abs((_heading(x["pose"]) - _heading(y["pose"]) + 180) % 360 - 180) for y in b] for x in a])
    close = np.argwhere((distance < max_distance_m) & (heading < max_heading_deg))
    order = np.argsort(distance[close[:, 0], close[:, 1]]) if len(close) else []
    chosen = [tuple(close[i]) for i in order[:pairs]]
    errors = [pair_errors(a[i], b[j], 50.0, False, 8)[0] for i, j in chosen]
    errors = np.concatenate(errors) if errors else np.array([])
    sun_a, sun_b = a[0].get("sun"), b[0].get("sun")
    return {
        "nearest_camera_distance_m": float(distance.min()),
        "frames_of_a_within_1m_of_b": int((distance.min(axis=1) < 1.0).sum()),
        "close_pairs_found": len(close),
        "cross_drive_median_rel_error": float(np.median(errors)) if errors.size else None,
        "cross_drive_within_5pct": float(np.mean(errors < 0.05)) if errors.size else None,
        "start_b_to_end_a_m": float(np.linalg.norm(pb[0] - pa[-1])),
        "sun_a": sun_a,
        "sun_b": sun_b,
    }


def split_at_jumps(entries, max_step_m=1.0):
    entries = sorted(entries, key=lambda entry: entry["frame_index"])
    pieces = [[entries[0]]]
    for previous, current in zip(entries, entries[1:]):
        step = np.linalg.norm(np.asarray(current["pose"])[:3, 3] - np.asarray(previous["pose"])[:3, 3])
        if step > max_step_m:
            pieces.append([])
        pieces[-1].append(current)
    return pieces


def read_heightmap(meta_tar, world):
    import io

    with tarfile.open(meta_tar) as tar:
        return np.load(io.BytesIO(tar.extractfile(f"_heightmaps/{world}.npy").read()))


def heightmap_residuals(entries, heightmap, resolution=0.025, frames=10, stride=16, max_depth=30.0):
    from scripts.check_reprojection import camera_matrix, depth_metres

    residuals = []
    for entry in entries[:: max(1, len(entries) // frames)][:frames]:
        depth, valid = depth_metres(entry, max_depth)
        height, width = depth.shape
        v, u = np.mgrid[0:height:stride, 0:width:stride]
        keep = valid[v, u]
        pixels = np.stack([u[keep], v[keep], np.ones(keep.sum())])
        points = np.linalg.inv(camera_matrix(entry, width, height)) @ pixels * depth[v, u][keep]
        pose = np.asarray(entry["pose"])
        world = pose[:3, :3] @ points + pose[:3, 3:4]
        i, j = np.round(world[1] / resolution).astype(int), np.round(world[0] / resolution).astype(int)
        inside = (i >= 0) & (i < heightmap.shape[0]) & (j >= 0) & (j < heightmap.shape[1])
        residuals.append(world[2][inside] - heightmap[i[inside], j[inside]])
    residuals = np.concatenate(residuals) if residuals else np.array([])
    return {
        "points": int(residuals.size),
        "median_m": float(np.median(residuals)) if residuals.size else None,
        "within_5cm": float(np.mean(np.abs(residuals) < 0.05)) if residuals.size else None,
    }


def prepare_drive(entries, sequence_id, output, size=384, root=None):
    import torch
    from PIL import Image

    from meld.data import depth_tensor, image_tensor, scale_intrinsics

    output = Path(output)
    root = Path(root) if root else output
    folder = output / sequence_id
    folder.mkdir(parents=True, exist_ok=True)
    manifest = []
    for entry in sorted(entries, key=lambda item: item["frame_index"]):
        name = f"{entry['frame_index']:06d}"
        rgb = image_tensor(entry["rgb"], size)
        Image.fromarray((rgb.permute(1, 2, 0).numpy() * 255).round().clip(0, 255).astype(np.uint8)).save(folder / f"{name}_rgb.png")

        raw = depth_tensor(entry["depth"], size)
        depth = raw * entry.get("depth_scale", 1.0)
        invalid = ~torch.isfinite(depth) | (depth <= 0)
        if entry.get("invalid_depth_value") is not None:
            invalid |= raw == entry["invalid_depth_value"]
        np.save(folder / f"{name}_depth.npy", torch.where(invalid, 0.0, depth).numpy().astype(np.float16))

        width, height = entry["intrinsics_resolution"]
        matrix = scale_intrinsics(torch.tensor(entry["intrinsics"], dtype=torch.float64), width, height, size)
        record = {
            "sequence_id": sequence_id,
            "frame_index": entry["frame_index"],
            "terrain": entry["world"],
            "rgb": str((folder / f"{name}_rgb.png").relative_to(root)),
            "depth": str((folder / f"{name}_depth.npy").relative_to(root)),
            "invalid_depth_value": 0,
            "features": str((folder / f"{name}_features.npy").relative_to(root)),
            "pose": entry["pose"],
            "intrinsics": matrix.tolist(),
            "intrinsics_resolution": [size, size],
        }
        if entry.get("shadow"):
            shadow = depth_tensor(entry["shadow"], size) > 0
            Image.fromarray(shadow.numpy().astype(np.uint8) * 255).save(folder / f"{name}_shadow.png")
            record["shadow"] = str((folder / f"{name}_shadow.png").relative_to(root))
        for key in ("sun", "leg"):
            if entry.get(key) is not None:
                record[key] = entry[key]
        manifest.append(record)
    return manifest
