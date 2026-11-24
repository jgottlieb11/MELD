import json

import numpy as np
from PIL import Image

from meld.data import SequenceDataset, load_depth
from meld.lusnar import SKY_DEPTH, camera_in_body, intrinsics, quaternion_wxyz_matrix, scene_entries
from scripts.check_reprojection import main as check
from scripts.convert_lusnar import main as convert

SIZE = 128


def write_pfm(path, depth):
    with open(path, "wb") as handle:
        handle.write(f"Pf\n{depth.shape[1]} {depth.shape[0]}\n-1.0\n".encode())
        handle.write(depth.astype("<f4").tobytes())


def render_ground(pose, matrix):
    v, u = np.mgrid[0:SIZE, 0:SIZE]
    rays = np.linalg.inv(matrix) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
    world = pose[:3, :3] @ rays
    t = -pose[2, 3] / world[2]
    depth = np.where((world[2] > 0) & (t > 0), t, SKY_DEPTH)
    return depth.reshape(SIZE, SIZE).astype(np.float32)


def make_scene(tmp_path, frames=12, gap_after=None, yaw_rate=0.02):
    scene = tmp_path / "Moon_1"
    for sub in ("RGB", "Depth"):
        (scene / "image1" / sub).mkdir(parents=True)
    matrix = np.array(intrinsics())
    matrix[:2] *= SIZE / 1024
    matrix[:2, 2] = (SIZE - 1) / 2

    rows = []
    for step in range(frames * 10 + 30):
        time = 1_000_000_000 + step * 10_000_000
        yaw = yaw_rate * step / 10
        half = yaw / 2
        rows.append([time, 0.03 * step * np.cos(yaw), 0.03 * step * np.sin(yaw), 0.0,
                     np.cos(half), 0.0, 0.0, np.sin(half)] + [0.0] * 9)
    with open(scene / "Rover_pose.txt", "w") as handle:
        for row in rows:
            handle.write(f"{int(row[0])} " + " ".join(f"{value:.9f}" for value in row[1:]) + "\n")

    for frame in range(frames):
        step = frame * 10 + (20 if gap_after is not None and frame > gap_after else 0)
        time = 1_000_000_000 + step * 10_000_000
        body = np.eye(4)
        body[:3, :3] = quaternion_wxyz_matrix(rows[step][4:8])
        body[:3, 3] = rows[step][1:4]
        pose = body @ camera_in_body()
        Image.fromarray(np.zeros((SIZE, SIZE, 3), np.uint8)).save(scene / "image1" / "RGB" / f"{time}.png")
        write_pfm(scene / "image1" / "Depth" / f"{time}.pfm", render_ground(pose, matrix))
    return scene


def test_camera_frame_looks_forward_and_down():
    pose = camera_in_body()
    forward, right, down = pose[:3, 2], pose[:3, 0], pose[:3, 1]
    assert forward[0] > 0.9 and forward[2] > 0.3
    assert np.allclose(right, [0, 1, 0])
    assert down[2] > 0.9
    assert np.isclose(np.linalg.det(pose[:3, :3]), 1.0)


def test_pfm_rows_are_top_to_bottom(tmp_path):
    depth = np.arange(12, dtype=np.float32).reshape(3, 4)
    write_pfm(tmp_path / "d.pfm", depth)
    assert np.array_equal(load_depth(tmp_path / "d.pfm"), depth)


def test_convert_and_load(tmp_path, monkeypatch):
    scene = make_scene(tmp_path, frames=12)
    output = tmp_path / "lusnar.jsonl"
    convert([str(scene), "--output", str(output)])
    entries = [json.loads(line) for line in output.open()]
    assert len(entries) == 12 and {entry["sequence_id"] for entry in entries} == {"lusnar/Moon_1/0"}

    for entry in entries:
        path = tmp_path / entry["features"]
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path.with_suffix(".npy"), np.zeros((4, 8), np.float32))
        entry["features"] = str(path.with_suffix(".npy"))
    output.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    sample = SequenceDataset(output, history=8, max_depth=50.0)[0]
    assert sample["intrinsics"][-1, 0, 0].item() == np.float32(610.17784 * 384 / 1024)
    assert sample["valid"].any() and not sample["valid"].all()


def test_timestamp_gap_splits_sequence(tmp_path):
    entries, _ = scene_entries(make_scene(tmp_path, frames=12, gap_after=5))
    assert {entry["sequence_id"] for entry in entries} == {"lusnar/Moon_1/0", "lusnar/Moon_1/1"}
    assert [entry["frame_index"] for entry in entries][:7] == [0, 1, 2, 3, 4, 5, 0]


def test_reprojection_check_accepts_correct_and_flags_wrong_pitch(tmp_path):
    scene = make_scene(tmp_path, frames=8)
    good, bad = tmp_path / "good.jsonl", tmp_path / "bad.jsonl"
    convert([str(scene), "--output", str(good)])
    convert([str(scene), "--output", str(bad), "--pitch-down-deg", "10"])
    good_errors = check([str(good), "--stride", "4", "--offset", "6"])
    bad_errors = check([str(bad), "--stride", "4", "--offset", "6"])
    assert np.median(good_errors["z-depth"]) < 0.02
    assert np.median(good_errors["ray-length depth"]) > 2 * np.median(good_errors["z-depth"])
    assert np.median(bad_errors["z-depth"]) > 0.1
