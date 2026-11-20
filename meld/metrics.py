import torch


def depth_metrics(prediction, target, valid):
    mask = valid & torch.isfinite(target) & (target > 0)
    if not mask.any():
        return {"absrel": float("nan"), "rmse": float("nan"), "delta1": float("nan"), "pixels": 0}
    p = prediction[mask].clamp_min(1e-3)
    t = target[mask]
    relative = (p - t).abs() / t
    ratio = torch.maximum(p / t, t / p)
    return {
        "absrel": relative.mean().item(),
        "rmse": torch.sqrt((p - t).square().mean()).item(),
        "delta1": (ratio < 1.25).float().mean().item(),
        "pixels": int(mask.sum().item()),
    }
