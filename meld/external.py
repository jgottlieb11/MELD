import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

from meld.data import load_depth

USD_TO_OPENCV = np.diag([1.0, -1.0, -1.0])


def quaternion_matrix(w, x, y, z):
    q = np.array([w, x, y, z], dtype=np.float64)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pinhole(fx, width, height, fy=None):
    return [[fx, 0.0, (width - 1) / 2], [0.0, fy or fx, (height - 1) / 2], [0.0, 0.0, 1.0]]


def shoemaker_entries(root, aperture_mm=20.955, convention="usd", max_depth=15.0):
    """LunarSim Shoemaker traverse: one drive, poses from annotations.json (camera-to-world, quaternion w,x,y,z,
    USD camera axes). Depth PNGs are distance along the ray in mm; prepare_square converts them to z-depth."""
    root = Path(root)
    info = json.loads((root / "dataset_info.json").read_text())["camera"]
    width, height = info["resolution"]
    fx = info["focal_length_mm"] / aperture_mm * width
    images = json.loads((root / "annotations.json").read_text())["images"]
    entries = []
    for image in images:
        name = Path(image["file_name"]).name
        pose = np.eye(4)
        pose[:3, :3] = quaternion_matrix(*image["camera_orientation"])
        if convention == "usd":
            pose[:3, :3] = pose[:3, :3] @ USD_TO_OPENCV
        pose[:3, 3] = image["camera_position"]
        entries.append({
            "sequence_id": "shoemaker",
            "terrain": "shoemaker",
            "frame_index": int(Path(name).stem),
            "rgb": str(root / "images" / name),
            "depth": str(root / "depth" / name),
            "depth_scale": 0.001,
            "depth_kind": "ray",
            "invalid_depth_value": 0,
            "max_depth": max_depth,
            "shadow": str(root / "shadow" / name),
            "pose": pose.tolist(),
            "intrinsics": pinhole(fx, width, height),
            "intrinsics_resolution": [width, height],
            "intrinsics_known": True,
        })
    return sorted(entries, key=lambda e: e["frame_index"])


def change3_entries(root, fx=None):
    """LuMon Chang'e-3: 168 single images, metric depth .npy and valid mask .npy. Intrinsics are not published."""
    root = Path(root)
    entries = []
    for path in sorted((root / "images").glob("*.png")):
        with Image.open(path) as image:
            width, height = image.size
        entries.append({
            "sequence_id": f"change3_{path.stem}",
            "terrain": "change3",
            "frame_index": 0,
            "rgb": str(path),
            "depth": str(root / "depth" / f"{path.stem}.npy"),
            "mask": str(root / "masks" / f"{path.stem}.npy"),
            "max_depth": 25.0,
            "pose": np.eye(4).tolist(),
            "intrinsics": pinhole(fx or float(width), width, height),
            "intrinsics_resolution": [width, height],
            "intrinsics_known": fx is not None,
        })
    return entries


def raw_depth(entry):
    raw = load_depth(entry["depth"]).astype(np.float32)
    depth = raw * entry.get("depth_scale", 1.0)
    valid = np.isfinite(depth) & (depth > 0)
    if entry.get("invalid_depth_value") is not None:
        valid &= raw != entry["invalid_depth_value"]
    if entry.get("max_depth") is not None:
        valid &= depth <= entry["max_depth"]
    if entry.get("mask"):
        valid &= np.load(entry["mask"]).astype(bool)
    if entry.get("depth_kind") == "ray":
        height, width = depth.shape
        matrix = np.asarray(entry["intrinsics"], dtype=np.float64)
        v, u = np.mgrid[0:height, 0:width]
        x = (u - matrix[0, 2]) / matrix[0, 0]
        y = (v - matrix[1, 2]) / matrix[1, 1]
        depth = depth / np.sqrt(x * x + y * y + 1.0)
    return np.where(valid, depth, 0.0).astype(np.float32)


def square_crop(width, height):
    side = min(width, height)
    return (width - side) // 2, (height - side) // 2, side


def resize(array, size, mode):
    tensor = torch.from_numpy(np.ascontiguousarray(array)).float()
    tensor = tensor.permute(2, 0, 1)[None] if tensor.ndim == 3 else tensor[None, None]
    options = {"align_corners": False} if mode == "bilinear" else {}
    return F.interpolate(tensor, size=(size, size), mode=mode, **options)[0]


def prepare_square(entries, output, size=384, root=None):
    """Centre-crop to a square, resize to size x size, and write 384 manifest records (same layout as OmniLRS)."""
    output = Path(output)
    root = Path(root) if root else output
    records = []
    for entry in entries:
        folder = output / entry["sequence_id"]
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{entry['frame_index']:06d}"
        rgb = np.asarray(Image.open(entry["rgb"]).convert("RGB"))
        height, width = rgb.shape[:2]
        left, top, side = square_crop(width, height)
        crop = (slice(top, top + side), slice(left, left + side))

        image = resize(rgb[crop].astype(np.float32) / 255, size, "bilinear").permute(1, 2, 0).numpy()
        Image.fromarray((image * 255).round().clip(0, 255).astype(np.uint8)).save(folder / f"{name}_rgb.png")
        depth = resize(raw_depth(entry)[crop], size, "nearest")[0].numpy()
        np.save(folder / f"{name}_depth.npy", depth.astype(np.float16))

        scale = size / side
        matrix = np.asarray(entry["intrinsics"], dtype=np.float64).copy()
        source_width, source_height = entry["intrinsics_resolution"]
        if (source_width, source_height) != (width, height):
            raise ValueError(f"{entry['rgb']}: intrinsics are for {source_width}x{source_height}, image is {width}x{height}")
        matrix[0, 2] -= left
        matrix[1, 2] -= top
        matrix[:2] *= scale
        matrix[0, 2] += 0.5 * scale - 0.5
        matrix[1, 2] += 0.5 * scale - 0.5

        record = {
            "sequence_id": entry["sequence_id"],
            "frame_index": entry["frame_index"],
            "terrain": entry["terrain"],
            "rgb": str((folder / f"{name}_rgb.png").relative_to(root)),
            "depth": str((folder / f"{name}_depth.npy").relative_to(root)),
            "invalid_depth_value": 0,
            "features": str((folder / f"{name}_features.npy").relative_to(root)),
            "pose": entry["pose"],
            "intrinsics": matrix.tolist(),
            "intrinsics_resolution": [size, size],
            "intrinsics_known": entry["intrinsics_known"],
        }
        if entry.get("shadow"):
            shadow = np.asarray(Image.open(entry["shadow"]))
            shadow = resize((shadow[crop] > 0).astype(np.float32), size, "nearest")[0].numpy() > 0
            Image.fromarray(shadow.astype(np.uint8) * 255).save(folder / f"{name}_shadow.png")
            record["shadow"] = str((folder / f"{name}_shadow.png").relative_to(root))
        for key in ("sun", "leg", "light"):
            if entry.get(key) is not None:
                record[key] = entry[key]
        records.append(record)
    return records


POLAR_SUNS = {"Sun_30": 30.0, "Sun_180": 180.0, "Sun_270": 270.0, "Sun_350": 350.0}


def read_calibration(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        if ":" in line:
            key, rest = line.split(":", 1)
            values[key.strip()] = np.array(rest.split(), dtype=np.float64)
    return values


def polar_rectifier(stereo_path, rectified_path):
    """Undistort-and-rectify maps for both POLAR cameras into the frame of the ground-truth range maps."""
    import cv2
    stereo, rectified = read_calibration(stereo_path), read_calibration(rectified_path)
    size = tuple(int(v) for v in stereo["IMAGE_WIDTH_HEIGHT"])
    left, right = stereo["CAMERA_MATRIX_LEFT"].reshape(3, 3), stereo["CAMERA_MATRIX_RIGHT"].reshape(3, 3)
    rotation, translation = stereo["ROTATION_MATRIX"].reshape(3, 3), stereo["TRANSLATION_VECTOR"]
    R1, R2 = cv2.stereoRectify(left, stereo["DISTORTION_COEFFICIENTS_LEFT"][None], right,
                               stereo["DISTORTION_COEFFICIENTS_RIGHT"][None], size, rotation, translation[:, None],
                               flags=cv2.CALIB_ZERO_DISPARITY)[:2]
    matrix = rectified["CAMERA_MATRIX_LEFT"].reshape(3, 3)
    maps = {
        "L": cv2.initUndistortRectifyMap(left, stereo["DISTORTION_COEFFICIENTS_LEFT"], R1, matrix, size, cv2.CV_32FC1),
        "R": cv2.initUndistortRectifyMap(right, stereo["DISTORTION_COEFFICIENTS_RIGHT"], R2, matrix, size, cv2.CV_32FC1),
    }
    return {"matrix": matrix, "maps": maps, "baseline": float(np.linalg.norm(translation)), "size": size}


def polar_rectify(path, rectifier, side="L"):
    import cv2
    raw = np.asarray(Image.open(path)).astype(np.float32)
    return cv2.remap(raw, *rectifier["maps"][side], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def polar_tone(raw):
    """12-bit linear -> 8-bit with sRGB-like gamma, like the rendered training images."""
    return (255 * np.clip(raw / 4095, 0, 1) ** (1 / 2.2)).round().astype(np.uint8)


def polar_depth(path):
    """Organized XYZ (mm) in the rectified left frame -> z-depth in metres, 0 = invalid."""
    import tifffile
    z = tifffile.imread(path)[..., 2].astype(np.float32) / 1000
    return np.where(np.isfinite(z) & (z > 0), z, 0).astype(np.float32)


def polar_exposure(path):
    return int(Path(path).stem.rsplit("_", 1)[1])


def polar_stereo_entries(terrain_dir, ground_truth, work, exposure=512, shadow_ratio=0.2, rectifier=None, calibration=None):
    """One POLAR terrain. Each position + room-light setting is a fixed-camera scene; its 4 sun angles are the frames."""
    terrain_dir, work = Path(terrain_dir), Path(work)
    terrain = terrain_dir.name.split("_")[0]
    if rectifier is None:
        calibration = next(terrain_dir.rglob("stereo.calibration"), None) or calibration
        if calibration is None:
            raise FileNotFoundError(f"{terrain_dir}: no stereo.calibration; pass --calibration")
        rectifier = polar_rectifier(calibration, Path(ground_truth) / "rectifiedMaps.calibration")
    width, height = rectifier["size"]
    entries = []
    for setup in sorted(p for p in terrain_dir.rglob("Pos*_*") if p.is_dir() and p.name[:4] in ("PosA", "PosB", "PosC")):
        position, light = setup.name.split("_")[0], setup.name.split("_")[-1]
        folder = work / terrain / setup.name
        folder.mkdir(parents=True, exist_ok=True)
        depth_path = folder / "depth.npy"
        np.save(depth_path, polar_depth(Path(ground_truth) / terrain / f"{position}_org-XYZ.tif"))
        images = {}
        for sun in POLAR_SUNS:
            found = [p for p in (setup / sun).glob("CamL_*.png") if polar_exposure(p) == exposure]
            if found:
                images[sun] = polar_rectify(found[0], rectifier)
        if len(images) < 2:
            continue
        brightest = np.max(list(images.values()), axis=0)
        for number, (sun, raw) in enumerate(images.items()):
            Image.fromarray(polar_tone(raw)).save(folder / f"{sun}_rgb.png")
            shadow = (raw < shadow_ratio * brightest) & (brightest > 0)
            Image.fromarray(shadow.astype(np.uint8) * 255).save(folder / f"{sun}_shadow.png")
            entries.append({
                "sequence_id": f"{terrain}_{setup.name}_d{number}",
                "terrain": f"{terrain}_{setup.name}",
                "frame_index": 0,
                "rgb": str(folder / f"{sun}_rgb.png"),
                "depth": str(depth_path),
                "invalid_depth_value": 0,
                "max_depth": 15.0,
                "shadow": str(folder / f"{sun}_shadow.png"),
                "pose": np.eye(4).tolist(),
                "intrinsics": rectifier["matrix"].tolist(),
                "intrinsics_resolution": [width, height],
                "intrinsics_known": True,
                "sun": {"azimuth_deg": POLAR_SUNS[sun], "elevation_deg": 0.0},
                "light": light,
            })
    return entries


def polar_alignment(left, right, depth, rectifier):
    """Correlation of the left image with the right image warped by the ground-truth disparity (valid pixels)."""
    import cv2
    height, width = depth.shape
    v, u = np.mgrid[0:height, 0:width].astype(np.float32)
    disparity = np.where(depth > 0, rectifier["matrix"][0, 0] * rectifier["baseline"] / np.maximum(depth, 1e-6), 0)
    scores = {}
    for name, shift in (("gt disparity", disparity), ("zero disparity", np.zeros_like(disparity))):
        warped = cv2.remap(right, (u - shift).astype(np.float32), v, cv2.INTER_LINEAR, borderValue=np.nan)
        ok = (depth > 0) & np.isfinite(warped) & (left > 0)
        a, b = left[ok] - left[ok].mean(), warped[ok] - warped[ok].mean()
        scores[name] = float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
    return scores
