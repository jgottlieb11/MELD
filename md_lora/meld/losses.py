"""
Training loss. All terms work on log-depth and ignore pixels without a depth label.

  silog      scale-invariant log loss of Eigen et al. (NeurIPS 2014) with lambda = 0.85, the usual setting
             for metric depth (Bhat et al., "AdaBins", CVPR 2021). Shadow pixels count `shadow_weight` times.
  gradient   multi-scale gradient matching of the log-depth error (Ranftl et al., "MiDaS", TPAMI 2020):
             keeps edges and slopes right where the image gives little signal.
  confidence binary cross-entropy: "is this pixel's depth within a factor 1.25 of the truth?"
"""
from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn.functional as F


def silog_loss(pred_log, gt_log, weight, lam: float = 0.85, eps: float = 1e-6):
    """pred_log, gt_log, weight: [N,1,H,W]; weight 0 = ignore. One value per image, then the mean."""
    g = (pred_log - gt_log) * (weight > 0)
    sw = weight.sum(dim=(1, 2, 3)).clamp(min=1.0)
    m1 = (weight * g).sum(dim=(1, 2, 3)) / sw
    m2 = (weight * g * g).sum(dim=(1, 2, 3)) / sw
    per_image = torch.sqrt((m2 - lam * m1 * m1).clamp(min=0) + eps)
    has = (weight.sum(dim=(1, 2, 3)) > 0).to(per_image.dtype)
    return (per_image * has).sum() / has.sum().clamp(min=1.0)


def gradient_loss(pred_log, gt_log, valid, scales: int = 4):
    """Mean absolute x / y gradient of the error map, at `scales` resolutions (each half the previous)."""
    total = pred_log.new_zeros(())
    for s in range(scales):
        step = 2 ** s
        r = (pred_log - gt_log)[:, :, ::step, ::step]
        m = valid[:, :, ::step, ::step].to(r.dtype)
        mx, my = m[:, :, :, 1:] * m[:, :, :, :-1], m[:, :, 1:, :] * m[:, :, :-1, :]
        gx = (r[:, :, :, 1:] - r[:, :, :, :-1]).abs() * mx
        gy = (r[:, :, 1:, :] - r[:, :, :-1, :]).abs() * my
        total = total + (gx.sum() + gy.sum()) / (mx.sum() + my.sum()).clamp(min=1.0)
    return total / scales


def confidence_loss(conf_logit, pred_log, gt_log, valid, delta: float = 1.25):
    target = ((pred_log.detach() - gt_log).abs() < math.log(delta)).to(conf_logit.dtype)
    m = valid.to(conf_logit.dtype)
    return (F.binary_cross_entropy_with_logits(conf_logit, target, reduction="none") * m).sum() / m.sum().clamp(min=1.0)


def meld_loss(out: Dict[str, torch.Tensor], depth: torch.Tensor, shadow: torch.Tensor, shadow_weight: float = 2.0,
              w_grad: float = 0.5, w_conf: float = 0.2, w_img: float = 0.5) -> Dict[str, torch.Tensor]:
    """
    out["log_depth"], out["conf_logit"]: [B,T,1,H,W]; depth [B,T,1,H,W] metres (0 = no label);
    shadow [B,T,1,H,W] bool. If the model also returns the image-only depth (memory G), that one is
    supervised too with weight w_img, so the image branch stays a good predictor on its own.
    """
    pred = out["log_depth"].flatten(0, 1)
    gt = depth.flatten(0, 1)
    valid = gt > 0
    gt_log = torch.log(gt.clamp(min=1e-3))
    weight = valid.to(pred.dtype) * (1.0 + (shadow_weight - 1.0) * shadow.flatten(0, 1).to(pred.dtype))
    terms = dict(silog=silog_loss(pred, gt_log, weight), grad=gradient_loss(pred, gt_log, valid),
                 conf=confidence_loss(out["conf_logit"].flatten(0, 1), pred, gt_log, valid))
    total = terms["silog"] + w_grad * terms["grad"] + w_conf * terms["conf"]
    img = out.get("log_depth_img")
    if img is not None and img is not out["log_depth"] and w_img > 0:
        img = img.flatten(0, 1)
        terms["img"] = silog_loss(img, gt_log, weight) + w_grad * gradient_loss(img, gt_log, valid)
        total = total + w_img * terms["img"]
    terms["total"] = total
    return terms
