import json

import numpy as np
import torch
from PIL import Image

from meld.baselines import FlatGround, MeanDepth, fit, world_rays
from scripts.check_shadows import summarize


def camera(pitch_deg, height):
    a = np.radians(pitch_deg)
    forward = np.array([0, np.cos(a), -np.sin(a)])
    right = np.array([1.0, 0, 0])
    down = np.cross(forward, right)
    pose = np.eye(4)
    pose[:3, :3] = np.stack([right, down, forward], 1)
    pose[2, 3] = height
    return torch.tensor(pose, dtype=torch.float32)


def plane_depth(pose, K, size, height):
    down = -world_rays(pose[None], K[None], size)[0, ..., 2]
    return torch.where(down > 0, height / down.clamp_min(1e-6), torch.zeros_like(down))


def test_flat_ground_recovers_a_plane():
    size, K = 16, torch.tensor([[12.0, 0, 7.5], [0, 12.0, 7.5], [0, 0, 1]])
    pose = camera(20, 1.1)
    truth = plane_depth(pose, K, size, 1.1)
    valid = (truth > 0) & (truth < 30)
    batch = {"depth": truth[None], "valid": valid[None], "poses": pose[None, None], "intrinsics": K[None, None]}
    height, depth_map = fit([batch], size)
    assert abs(height - 1.1) < 1e-3
    prediction = FlatGround(height, size, 30.0)(poses=batch["poses"], intrinsics=batch["intrinsics"])[0]
    assert torch.allclose(prediction[valid], truth[valid], rtol=1e-3)
    assert torch.allclose(MeanDepth(depth_map)(torch.zeros(2, 1))[1][valid], truth[valid], rtol=1e-3)
    assert prediction[0, 0] == 30.0


def test_shadow_summary(tmp_path):
    rgb = np.full((4, 4, 3), 200, np.uint8)
    rgb[:2] = 10
    shadow = np.zeros((4, 4), np.uint8)
    shadow[:2] = 255
    Image.fromarray(rgb).save(tmp_path / "rgb.png")
    Image.fromarray(shadow).save(tmp_path / "shadow.png")
    np.save(tmp_path / "depth.npy", np.full((4, 4), 2.0, np.float16))
    entry = {"rgb": str(tmp_path / "rgb.png"), "shadow": str(tmp_path / "shadow.png"), "depth": str(tmp_path / "depth.npy")}
    result = summarize([entry])
    assert result["median_shadow_share"] == 0.5
    assert result["median_shadow_darker_than_lit_median"] == 1.0
    assert result["median_lum_shadow"] < result["median_lum_lit"]
