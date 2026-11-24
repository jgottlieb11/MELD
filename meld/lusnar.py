import math
from pathlib import Path

import numpy as np

FOCAL_PX = 610.17784
SIZE_PX = 1024
LEFT_CAMERA_IN_BODY_M = (1.0, -0.155, -1.5)
CAMERA_PITCH_DOWN_DEG = 20.0
SKY_DEPTH = 65504.0
DEPTH_EXTENSIONS = (".pfm", ".npy", ".png", ".tif", ".tiff")


def intrinsics():
    centre = (SIZE_PX - 1) / 2
    return [[FOCAL_PX, 0.0, centre], [0.0, FOCAL_PX, centre], [0.0, 0.0, 1.0]]


def camera_in_body(pitch_down_deg=CAMERA_PITCH_DOWN_DEG, position=LEFT_CAMERA_IN_BODY_M):
    p = math.radians(pitch_down_deg)
    forward = [math.cos(p), 0.0, math.sin(p)]
    right = [0.0, 1.0, 0.0]
    down = [-math.sin(p), 0.0, math.cos(p)]
    transform = np.eye(4)
    transform[:3, :3] = np.array([right, down, forward]).T
    transform[:3, 3] = position
    return transform


def quaternion_wxyz_matrix(quaternion):
    w, x, y, z = np.asarray(quaternion, dtype=np.float64) / np.linalg.norm(quaternion)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def read_rover_poses(path):
    rows = np.loadtxt(path, dtype=np.float64, ndmin=2)
    stamps = np.loadtxt(path, dtype=np.int64, usecols=0, ndmin=1)
    order = np.argsort(stamps)
    return stamps[order], rows[order, 1:4], rows[order, 4:8]


def interpolate_pose(stamps, positions, quaternions, stamp, max_gap_ns):
    index = int(np.searchsorted(stamps, stamp))
    if index < len(stamps) and stamps[index] == stamp:
        a = b = index
    elif 0 < index < len(stamps):
        a, b = index - 1, index
    else:
        return None
    if stamps[b] - stamps[a] > max_gap_ns:
        return None
    t = 0.0 if a == b else (stamp - stamps[a]) / (stamps[b] - stamps[a])
    qa, qb = quaternions[a] / np.linalg.norm(quaternions[a]), quaternions[b] / np.linalg.norm(quaternions[b])
    if np.dot(qa, qb) < 0:
        qb = -qb
    angle = math.acos(min(1.0, float(np.dot(qa, qb))))
    if angle < 1e-8:
        q = qa
    else:
        q = (math.sin((1 - t) * angle) * qa + math.sin(t * angle) * qb) / math.sin(angle)
    pose = np.eye(4)
    pose[:3, :3] = quaternion_wxyz_matrix(q)
    pose[:3, 3] = (1 - t) * positions[a] + t * positions[b]
    return pose


def child(folder, name):
    for path in folder.iterdir():
        if path.is_dir() and path.name.lower() == name.lower():
            return path
    raise FileNotFoundError(f"no {name}/ in {folder}")


def frames(folder, extensions):
    return {path.stem: path for path in folder.iterdir() if path.suffix.lower() in extensions}


def scene_entries(scene, left="image1", features_root="data/features/lusnar", pitch_down_deg=CAMERA_PITCH_DOWN_DEG,
                  max_pose_gap_ms=50.0, gap_factor=2.0):
    scene = Path(scene)
    camera = child(scene, left)
    rgb = frames(child(camera, "RGB"), (".png",))
    depth = frames(child(camera, "Depth"), DEPTH_EXTENSIONS)
    pose_file = next(path for path in scene.iterdir() if path.name.lower() == "rover_pose.txt")
    stamps, positions, quaternions = read_rover_poses(pose_file)
    body_to_camera = camera_in_body(pitch_down_deg)

    names = sorted(set(rgb) & set(depth), key=int)
    missing = len(set(rgb) ^ set(depth))
    times = np.array([int(name) for name in names], dtype=np.int64)
    period = float(np.median(np.diff(times))) if len(times) > 1 else 0.0

    entries, skipped, part, frame_index = [], [], 0, 0
    for number, (name, time) in enumerate(zip(names, times)):
        if number and time - times[number - 1] > gap_factor * period:
            part, frame_index = part + 1, 0
        body = interpolate_pose(stamps, positions, quaternions, int(time), max_pose_gap_ms * 1e6)
        if body is None:
            skipped.append(name)
            part, frame_index = part + 1, 0
            continue
        sequence_id = f"lusnar/{scene.name}/{part}"
        entries.append(
            {
                "sequence_id": sequence_id,
                "frame_index": frame_index,
                "rgb": str(rgb[name]),
                "depth": str(depth[name]),
                "features": f"{features_root}/{scene.name}/{name}.pt",
                "pose": (body @ body_to_camera).tolist(),
                "intrinsics": intrinsics(),
                "intrinsics_resolution": [SIZE_PX, SIZE_PX],
                "invalid_depth_value": SKY_DEPTH,
                "timestamp_ns": int(time),
            }
        )
        frame_index += 1
    return entries, {"frames": len(names), "unpaired": missing, "no_pose": len(skipped), "period_ms": period / 1e6}
