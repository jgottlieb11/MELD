import math

import torch

from meld.geometry import project_memory

SIDE = 4
SIZE = 8
K = torch.tensor([[8.0, 0.0, 3.5], [0.0, 8.0, 3.5], [0.0, 0.0, 1.0]])


def project(target_pose, depth=4.0):
    features = torch.arange(SIDE * SIDE, dtype=torch.float32).reshape(1, 1, SIDE * SIDE, 1)
    depths = torch.full((1, 1, SIDE * SIDE), depth)
    poses = torch.eye(4).reshape(1, 1, 4, 4)
    observed = torch.ones(1, 1, SIDE * SIDE, dtype=torch.bool)
    output, confidence = project_memory(
        features, depths, poses, K.reshape(1, 1, 3, 3), target_pose[None], K[None], observed, SIZE
    )
    return output.reshape(SIDE, SIDE), confidence.reshape(SIDE, SIDE)


def test_sideways_translation_shifts_one_token():
    pose = torch.eye(4)
    pose[0, 3] = 1.0
    output, confidence = project(pose)
    source = torch.arange(SIDE * SIDE, dtype=torch.float32).reshape(SIDE, SIDE)
    assert torch.equal(output[:, :-1], source[:, 1:])
    assert torch.equal(confidence[:, -1], torch.zeros(SIDE))
    assert confidence[:, :-1].all()


def test_roll_about_optical_axis_rotates_tokens():
    angle = math.pi / 2
    pose = torch.eye(4)
    pose[:2, :2] = torch.tensor([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    output, confidence = project(pose)
    assert confidence.all()
    for row in range(SIDE):
        for column in range(SIDE):
            assert output[row, column] == column * SIDE + SIDE - 1 - row
