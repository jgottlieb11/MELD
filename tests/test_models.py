import torch

from meld.geometry import project_memory
from meld.models import Base, MELDK, MELDG


def test_prediction_shapes():
    tokens = torch.randn(2, 3, 4, 16)
    rgb = torch.rand(2, 3, 3, 32, 32)
    poses = torch.eye(4).repeat(2, 3, 1, 1)
    intrinsics = torch.eye(3).repeat(2, 3, 1, 1)
    for model in (Base(16, 16, 32), MELDK(16, 16, 32), MELDG(16, 16, 32)):
        prediction = model(tokens, poses=poses, intrinsics=intrinsics, rgb=rgb)
        assert prediction.shape == (2, 32, 32)
        assert torch.isfinite(prediction).all()


def test_identity_projection():
    features = torch.arange(12, dtype=torch.float32).reshape(1, 1, 4, 3)
    depths = torch.ones(1, 1, 4)
    poses = torch.eye(4).reshape(1, 1, 4, 4)
    intrinsics = torch.eye(3).reshape(1, 1, 3, 3)
    observed = torch.ones(1, 1, 4, dtype=torch.bool)
    projected, confidence = project_memory(
        features, depths, poses, intrinsics, poses[:, 0], intrinsics[:, 0], observed, 2
    )
    assert torch.allclose(projected, features[:, 0])
    assert confidence.sum() == 4
