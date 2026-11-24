import json

import numpy as np
import pytest
import torch
from PIL import Image

from meld.data import SequenceDataset, scale_intrinsics, validate_entry


def frame(tmp_path, sequence, index, depth=None, width=8, height=6):
    folder = tmp_path / sequence
    folder.mkdir(exist_ok=True)
    Image.fromarray(np.full((height, width, 3), 128, np.uint8)).save(folder / f"{index}.png")
    np.savez(folder / f"{index}_depth.npz", depth=np.full((height, width), 2.0, np.float32) if depth is None else depth)
    np.save(folder / f"{index}_features.npy", np.full((4, 16), index, np.float32))
    return {
        "sequence_id": sequence,
        "frame_index": index,
        "rgb": str(folder / f"{index}.png"),
        "depth": str(folder / f"{index}_depth.npz"),
        "features": str(folder / f"{index}_features.npy"),
        "pose": np.eye(4).tolist(),
        "intrinsics": [[4.0, 0.0, 3.5], [0.0, 4.0, 2.5], [0.0, 0.0, 1.0]],
    }


def write(tmp_path, entries):
    path = tmp_path / "manifest.jsonl"
    path.write_text("".join(json.dumps(entry) + "\n" for entry in entries))
    return path


def test_windows_do_not_cross_gaps_or_sequences(tmp_path):
    entries = [frame(tmp_path, "a", i) for i in [0, 1, 2, 3, 4, 6, 7, 8, 9]]
    entries += [frame(tmp_path, "b", i) for i in range(3)]
    dataset = SequenceDataset(write(tmp_path, entries), history=2, image_size=4)
    ends = [(window[-1]["sequence_id"], window[-1]["frame_index"]) for window in dataset.windows]
    assert sorted(ends) == [("a", 2), ("a", 3), ("a", 4), ("a", 8), ("a", 9), ("b", 2)]
    sample = dataset[0]
    assert sample["features"].shape == (3, 4, 16)
    assert sample["rgb"].shape == (3, 3, 4, 4)


def test_intrinsics_keep_the_image_centre():
    matrix = torch.tensor([[4.0, 0.0, 3.5], [0.0, 4.0, 2.5], [0.0, 0.0, 1.0]])
    scaled = scale_intrinsics(matrix, 8, 6, 4)
    assert torch.allclose(scaled, torch.tensor([[2.0, 0.0, 1.5], [0.0, 8 / 3, 1.5], [0.0, 0.0, 1.0]]))


def test_npz_depth_and_validity(tmp_path):
    depth = np.full((6, 8), 3.0, np.float32)
    depth[0] = np.inf
    depth[-1] = 40.0
    entries = [frame(tmp_path, "a", i, depth) for i in range(2)]
    sample = SequenceDataset(write(tmp_path, entries), history=1, image_size=8)[0]
    assert sample["depth"].shape == (8, 8)
    assert torch.allclose(sample["depth"][sample["valid"]], torch.tensor(3.0))
    assert not sample["valid"][0].any() and not sample["valid"][-1].any()
    assert not sample["shadow"].any()


def test_millimetre_png_depth(tmp_path):
    entries = []
    for i in range(2):
        entry = frame(tmp_path, "a", i)
        path = tmp_path / f"{i}_mm.png"
        values = np.full((6, 8), 2500, np.uint16)
        values[0] = 0
        Image.fromarray(values).save(path)
        entry.update(depth=str(path), depth_scale=0.001, invalid_depth_value=0)
        entries.append(entry)
    sample = SequenceDataset(write(tmp_path, entries), history=1, image_size=8)[0]
    assert torch.allclose(sample["depth"][sample["valid"]], torch.tensor(2.5))
    assert not sample["valid"][0].any()


def test_validation_rejects_bad_records(tmp_path):
    entry = frame(tmp_path, "a", 0)
    validate_entry(entry)
    for key, value in [
        ("pose", (2 * np.eye(4)).tolist()),
        ("pose", np.eye(3).tolist()),
        ("intrinsics", [[0.0, 0, 1], [0, 1, 1], [0, 0, 1]]),
        ("frame_index", 1.0),
    ]:
        with pytest.raises(ValueError):
            validate_entry({**entry, key: value})
    with pytest.raises(ValueError):
        validate_entry({k: v for k, v in entry.items() if k != "features"})


def test_duplicate_frames_are_rejected(tmp_path):
    entries = [frame(tmp_path, "a", 0), frame(tmp_path, "a", 0), frame(tmp_path, "a", 1)]
    with pytest.raises(ValueError, match="duplicate"):
        SequenceDataset(write(tmp_path, entries), history=1)
