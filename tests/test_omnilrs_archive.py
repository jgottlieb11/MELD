import json
import tarfile

import numpy as np
import pytest
from PIL import Image

from meld.data import SequenceDataset
from meld.omnilrs import (compare_drives, drive_entries, drive_summary, extract_worlds, heightmap_residuals, leg_of,
                          read_meta)
from scripts.baselines import main as baselines
from scripts.check_shadows import main as check_shadows
from scripts.prepare_omnilrs import main as prepare

K = [[64.0, 0.0, 32.0], [0.0, 64.0, 24.0], [0.0, 0.0, 1.0]]


def pose(x):
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack([[0, -1, 0], [0, 0, -1], [1, 0, 0]])
    matrix[:3, 3] = [x, 0, 1]
    return matrix


def write_drive(folder, drive, frames=12):
    for name in ("rgb", "depth", "shadow"):
        (folder / name).mkdir(parents=True)
    legs = [{"n": 6, "sun_elev_deg": 2.0, "sun_az_deg": 100.0}, {"n": 6, "sun_elev_deg": 5.0, "sun_az_deg": 130.0}]
    if drive == 1:
        legs = [{"n": frames, "sun_elev_deg": 8.0, "sun_az_deg": 90.0}]
    meta = {"name": folder.name, "n_frames": frames, "width": 64, "height": 48, "K": K,
            "plan": {"kind": "repeat" if drive == 0 else "single", "legs": legs}, "stats": {"valid_frac": 0.9}}
    (folder / "meta.json").write_text(json.dumps(meta))
    np.save(folder / "poses.npy", np.stack([pose(0.1 * i + (1.0 if drive == 0 and i >= 6 else 0.0)) for i in range(frames)]))
    np.savez(folder / "frames.npz", index=np.arange(frames), valid_frame=np.arange(frames) != frames - 1)
    for i in range(frames):
        rgb = np.zeros((48, 64, 3), np.uint8)
        rgb[:, :32] = 200
        Image.fromarray(rgb).save(folder / "rgb" / f"{i:06d}.png")
        depth = np.full((48, 64), 5000, np.uint16)
        depth[:4] = 0
        Image.fromarray(depth).save(folder / "depth" / f"{i:06d}.png")
        shadow = np.zeros((48, 64), np.uint8)
        shadow[24:, :32] = 1
        shadow[24:, 32:] = 2
        Image.fromarray(shadow).save(folder / "shadow" / f"{i:06d}.png")


@pytest.fixture
def source(tmp_path):
    source = tmp_path / "OmniLRS"
    source.mkdir()
    for seed in range(2):
        shard = f"s{seed:06d}"
        with tarfile.open(source / f"{shard}.tar", "w") as tar:
            for world in range(2):
                for drive in range(2):
                    name = f"{shard}_w{world:04d}_d{drive:02d}"
                    write_drive(tmp_path / "build" / name, drive)
                    tar.add(tmp_path / "build" / name, arcname=name)
    (tmp_path / "build" / "_done").mkdir()
    (tmp_path / "build" / "_done" / "s000000.json").write_text(json.dumps({"seed": 0, "frames": 48}))
    (tmp_path / "build" / "_done" / "environment.json").write_text("{}")
    with tarfile.open(source / "meta.tar", "w") as tar:
        tar.add(tmp_path / "build" / "_done", arcname="_done")
    return source


def test_meta_extract_and_entries(source, tmp_path):
    assert read_meta(source / "meta.tar")["shards"]["s000000"]["frames"] == 48
    drives = extract_worlds(source, ["s000001_w0001"], tmp_path / "raw")
    assert list(drives) == ["s000001_w0001_d00", "s000001_w0001_d01"]
    assert not (tmp_path / "raw" / "s000001_w0000_d00").exists()
    assert extract_worlds(source / "gone", ["s000001_w0001"], tmp_path / "raw") == drives

    entries = drive_entries(drives["s000001_w0001_d00"])
    assert [e["leg"] for e in entries] == [0] * 6 + [1] * 5
    assert entries[6]["sun"] == {"elevation_deg": 5.0, "azimuth_deg": 130.0}
    summary = drive_summary(entries)
    assert summary["legs"] == 2 and abs(summary["leg_boundary_jumps_m"][0] - 1.1) < 1e-9
    assert summary["with_shadow_mask"] == 11 and summary["missing_indices"] == 0
    with pytest.raises(IndexError):
        leg_of({"plan": {"legs": [{"n": 2, "sun_elev_deg": 0, "sun_az_deg": 0}]}}, 2)


def test_prepare_end_to_end(source, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    prepare([str(source), "--work", "raw", "--output", "data/pilot", "--image-size", "32",
             "--train", "s000000_w0000", "s000000_w0001", "--val", "s000001_w0000"])
    train = [json.loads(line) for line in open("data/pilot/train.jsonl")]
    val = [json.loads(line) for line in open("data/pilot/val.jsonl")]
    assert len(train) == 2 * 2 * 11 and len(val) == 2 * 11
    assert {e["terrain"] for e in val} == {"s000001_w0000"}
    assert {e["sequence_id"] for e in val} == {"omnilrs_s000001_w0000_d00_part0", "omnilrs_s000001_w0000_d00_part1",
                                              "omnilrs_s000001_w0000_d01"}

    entry = train[0]
    assert entry["intrinsics_resolution"] == [32, 32]
    assert np.allclose(entry["intrinsics"], [[32, 0, 15.75], [0, 64 * 32 / 48, 24.5 * 32 / 48 - 0.5], [0, 0, 1]])
    assert np.allclose(entry["pose"], pose(0.0))

    for record in train:
        np.save(record["features"], np.zeros((4, 8), np.float16))
    data = SequenceDataset("data/pilot/train.jsonl", history=8, image_size=32, max_depth=30, current_only=True)
    assert len(data) == 2 * (11 - 8)
    sample = data[0]
    assert sample["features"].shape == (1, 4, 8) and sample["rgb"].shape == (1, 3, 32, 32)
    assert np.allclose(sample["depth"][sample["valid"]], 5.0, atol=0.01)
    assert not sample["valid"][:2].any() and sample["valid"][3:].all()
    assert sample["shadow"][16:].all() and not sample["shadow"][:16].any()
    assert sample["rgb"][0, 0, :, :16].mean() > 0.7 and sample["rgb"][0, 0, :, 17:].max() == 0

    summary = json.load(open("data/pilot/summary.json"))
    drive = summary["drives"]["omnilrs_s000000_w0000_d00"]
    assert drive["kind"] == "repeat" and drive["frames"] == 11 and abs(drive["step_median_m"] - 0.1) < 1e-6
    assert len(drive["sequences"]) == 2 and drive["temporal_gaps"] == []

    for record in val:
        np.save(record["features"], np.zeros((4, 8), np.float16))
    config = {"model": "base", "channels": 8, "width": 8, "image_size": 32, "history": 8, "max_depth": 30.0,
              "batch_size": 2, "num_workers": 0, "train_manifest": "data/pilot/train.jsonl",
              "val_manifest": "data/pilot/val.jsonl"}
    (tmp_path / "config.yaml").write_text(json.dumps(config))
    baselines(["--config", "config.yaml", "--output", "baselines.json"])
    scored = json.load(open("baselines.json"))
    assert abs(scored["flat_ground"]["overall"]["pixels"] - scored["mean_depth"]["overall"]["pixels"]) == 0
    assert scored["mean_depth"]["overall"]["absrel"] < 0.01
    check_shadows(["data/pilot/val.jsonl", "--figure", "shadows.png", "--summary", "data/pilot/summary.json"])
    assert (tmp_path / "shadows.png").exists()


def test_compare_drives_detects_shared_frame(source, tmp_path):
    drives = extract_worlds(source, ["s000000_w0000"], tmp_path / "raw")
    a, b = (drive_entries(folder) for folder in drives.values())
    result = compare_drives(a, b)
    assert result["nearest_camera_distance_m"] < 1e-6
    assert result["cross_drive_median_rel_error"] < 1e-3
    assert drive_summary(a)["sun_first"] != drive_summary(b)["sun_first"]


def test_heightmap_residuals(tmp_path):
    Image.fromarray(np.full((48, 64), 1000, np.uint16)).save(tmp_path / "d.png")
    down = np.eye(4)
    down[:3, :3] = np.column_stack([[1, 0, 0], [0, -1, 0], [0, 0, -1]])
    down[:3, 3] = [1, 1, 1]
    entry = {"depth": str(tmp_path / "d.png"), "depth_scale": 0.001, "invalid_depth_value": 0, "pose": down.tolist(),
             "intrinsics": K, "intrinsics_resolution": [64, 48]}
    flat = heightmap_residuals([entry], np.zeros((100, 100)), 0.025, stride=4)
    raised = heightmap_residuals([entry], np.full((100, 100), 0.3), 0.025, stride=4)
    assert flat["points"] > 100 and abs(flat["median_m"]) < 1e-9 and flat["within_5cm"] == 1.0
    assert abs(raised["median_m"] + 0.3) < 1e-9 and raised["within_5cm"] == 0.0
