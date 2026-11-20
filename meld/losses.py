import torch


def silog(prediction, target, valid, shadow, shadow_weight=2.0, variance_weight=0.85):
    weights = valid.float() * (1 + (shadow_weight - 1) * shadow.float())
    count = weights.sum().clamp_min(1)
    target = torch.where(valid, target, torch.ones_like(target))
    error = prediction.clamp_min(1e-3).log() - target.clamp_min(1e-3).log()
    mean = (weights * error).sum() / count
    second_moment = (weights * error.square()).sum() / count
    return torch.sqrt((second_moment - variance_weight * mean.square()).clamp_min(1e-9))
