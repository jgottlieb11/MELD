#!/usr/bin/env python3
"""
Evaluate a trained model on drives in the MELD format.

  python eval.py --data /data/MELD-LunarDrives --split val --ckpt runs/G/last.pt --out runs/G/val.json \
      --vjepa_repo ~/vjepa2 --vjepa_ckpt ~/vjepa2_1_vitl_dist_vitG_384.pt

Two modes:
  --mode clips (default)  the same fixed set of 8-frame clips for every model (half of them span the first and
                          the second pass over the same ground). Memory starts empty at every clip, so G and K see
                          exactly the same earlier frames. This is the main comparison.
  --mode drives           whole drives, frame by frame, memory never reset (long-memory test).

  --pose_warp          use with a no-memory checkpoint: the pose-warp baseline (memory without learning)
  --pose_noise_rot / --pose_noise_trans   give the model drifting poses (labels and buckets use true poses)
  --align              per-image scale + shift fit before scoring (LuMon protocol), for comparing with non-metric models
  --oracle_write       diagnostic upper bound: memory stores TRUE depth. Never report it as a MELD result.
                       (also works with --pose_warp: the warp then pastes TRUE depth, i.e. "pasting check")
  --relight            SYNTHETIC SHADOW test (clips mode): the last frame of each clip gets an artificial
                       cast shadow at each gain in --gains; history frames are untouched. See meld/metrics.py.
  --history 1,3,7,15   with --relight: score the same last frame with only the last N earlier frames as
                       history (memory-size ablation). Clips are sampled with length max(N)+1.

Numbers are means over images of AbsRel / RMSE / delta1 / SILog for five pixel groups:
all, lit, shadow, shadow_seen (was lit in an earlier frame of the same clip / drive), shadow_never.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from types import SimpleNamespace

import torch

from meld.data import DriveClips, DriveSequence, list_drives, split_drives
from meld.geometry import drift_poses
from meld.memory import luminance
from meld.metrics import MetricLog, RelightLog, SeenTracker, darken, synthetic_shadow_mask
from meld.model import build_model
from meld.posewarp import PoseWarp


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val", choices=["val", "train", "all"])
    ap.add_argument("--mode", default="clips", choices=["clips", "drives"])
    ap.add_argument("--vjepa_repo", default="~/vjepa2")
    ap.add_argument("--vjepa_ckpt", default="~/vjepa2_1_vitl_dist_vitG_384.pt")
    ap.add_argument("--encoder", default=None, help="optional check: must match the encoder the checkpoint was trained with")
    ap.add_argument("--size", type=int, default=384)
    # clips mode (fixed seed, so every model gets the identical clips)
    ap.add_argument("--n_clips", type=int, default=500)
    ap.add_argument("--clip_len", type=int, default=8)
    ap.add_argument("--max_stride", type=int, default=16)
    ap.add_argument("--p_revisit", type=float, default=0.5)
    ap.add_argument("--clip_seed", type=int, default=2026)
    # drives mode
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--max_drives", type=int, default=0)
    ap.add_argument("--seen_prev_stride", type=int, default=1)
    # options for both
    ap.add_argument("--pose_warp", action="store_true")
    ap.add_argument("--oracle_write", action="store_true")
    ap.add_argument("--pose_noise_rot", type=float, default=0.0)
    ap.add_argument("--pose_noise_trans", type=float, default=0.0)
    ap.add_argument("--align", action="store_true",
                    help="per-image least-squares scale + shift before scoring (for the table with non-metric models)")
    ap.add_argument("--seed", type=int, default=0)
    # synthetic shadow test (fixed before any result was seen; do not tune on results)
    ap.add_argument("--relight", action="store_true")
    ap.add_argument("--gains", default="1,0.5,0.25,0.125,0.0625,0.03125,0",
                    help="brightness factor inside the synthetic shadow; 1 = no shadow (control), 0 = black")
    ap.add_argument("--history", default="7", help="comma list of history lengths (earlier frames) for --relight")
    ap.add_argument("--shadow_cover", type=float, default=0.4)
    return ap.parse_args(argv)


@torch.no_grad()
def run_sequence(model, items, args, device, log: MetricLog, gen: torch.Generator, chunk: int = 16) -> None:
    """items: list of frames in order (image, K, T_wc, depth, shadow). Memory starts empty here."""
    state, tracker = model.init_state(1), SeenTracker(prev_stride=args.seen_prev_stride)
    warp = PoseWarp() if args.pose_warp else None
    T_true = torch.stack([it["T_wc"] for it in items])
    T_model = drift_poses(T_true[None], args.pose_noise_rot, args.pose_noise_trans, gen)[0]
    for s in range(0, len(items), chunk):
        part = items[s:s + chunk]
        images = torch.stack([it["image"] for it in part]).to(device)
        levels, hw = model.backbone(images)
        for j, it in enumerate(part):
            t = s + j
            K, depth, shadow = it["K"].to(device), it["depth"].to(device), it["shadow"].to(device)
            frame = dict(image=images[j:j + 1], K=K[None], T_wc=T_model[t][None].to(device), t=t)
            out, state = model.step([l[j:j + 1] for l in levels], hw, frame, state,
                                    depth[None] if args.oracle_write else None)
            pred = torch.exp(out["log_depth"])
            if warp is not None:
                pred = warp(frame["image"], frame["K"], frame["T_wc"], pred, torch.sigmoid(out["conf_logit"]),
                            depth[None] if args.oracle_write else None)
            seen = tracker.update(depth, shadow, K, T_true[t].to(device))
            if bool(it.get("valid_frame", True)):
                log.add(pred[0], depth, shadow, seen)


@torch.no_grad()
def run_relight(model, items, args, device, logs: dict, gen: torch.Generator, seed: int) -> None:
    """One clip. The last frame is scored at every gain, for every history length. logs[(h, gain)] -> RelightLog."""
    n = len(items)
    T_true = torch.stack([it["T_wc"] for it in items])
    T_model = drift_poses(T_true[None], args.pose_noise_rot, args.pose_noise_trans, gen)[0]
    images = torch.stack([it["image"] for it in items]).to(device)
    hist_levels, hw = model.backbone(images[:-1])                         # history frames, as rendered
    last = items[-1]
    depth, shadow, K = last["depth"].to(device), last["shadow"].to(device), last["K"].to(device)
    H, W = depth.shape[-2:]
    mask = synthetic_shadow_mask(H, W, seed, args.shadow_cover).to(device)
    scored = mask & ~shadow & (depth > 0)                                 # lit in the render, now in synthetic shadow
    dark = torch.stack([darken(images[-1], mask, g) for g in args.gain_list])
    dark_levels, _ = model.backbone(dark)                                 # one pass for all gains
    lum = luminance(dark)
    for h in args.history_list:
        state, tracker = model.init_state(1), SeenTracker(prev_stride=args.seen_prev_stride)
        warp = PoseWarp() if args.pose_warp else None
        for t in range(n - 1 - h, n - 1):
            it = items[t]
            d_t = it["depth"].to(device)
            frame = dict(image=images[t:t + 1], K=it["K"].to(device)[None], T_wc=T_model[t][None].to(device), t=t - (n - 1 - h))
            out, state = model.step([l[t:t + 1] for l in hist_levels], hw, frame, state,
                                    d_t[None] if args.oracle_write else None)
            if warp is not None:
                warp(frame["image"], frame["K"], frame["T_wc"], torch.exp(out["log_depth"]),
                     torch.sigmoid(out["conf_logit"]), d_t[None] if args.oracle_write else None)
            tracker.update(d_t, it["shadow"].to(device), it["K"].to(device), T_true[t].to(device))
        seen = tracker.update(depth, scored, K, T_true[-1].to(device))
        for gi, g in enumerate(args.gain_list):
            frame = dict(image=dark[gi:gi + 1], K=K[None], T_wc=T_model[-1][None].to(device), t=h)
            out, _ = model.step([l[gi:gi + 1] for l in dark_levels], hw, frame, copy.deepcopy(state))
            pred = torch.exp(out["log_depth"])
            if warp is not None:
                pred = copy.deepcopy(warp)(frame["image"], frame["K"], frame["T_wc"], pred, torch.sigmoid(out["conf_logit"]))
            logs[(h, g)].add(pred[0], depth, mask, scored, seen, lum[gi])


def evaluate_relight(model, args, device) -> dict:
    model.eval()
    args.gain_list = [float(x) for x in args.gains.split(",")]
    args.history_list = sorted(int(x) for x in args.history.split(","))
    clip_len = max(args.history_list) + 1
    logs = {(h, g): RelightLog(align=args.align) for h in args.history_list for g in args.gain_list}
    gen = torch.Generator().manual_seed(args.seed)
    ds = DriveClips(args.data, args.split, clip_len, args.size, args.max_stride, args.p_revisit,
                    clips_per_epoch=args.n_clips, augment=None, seed=args.clip_seed)
    for i in range(len(ds)):
        c = ds[i]
        items = [{k: v[t] for k, v in c.items()} for t in range(clip_len)]
        run_relight(model, items, args, device, logs, gen, seed=args.clip_seed * 100003 + i)
    res = {f"history{h}": {f"gain{g:g}": logs[(h, g)].summary() for g in args.gain_list} for h in args.history_list}
    return dict(label="SYNTHETIC SHADOW (not real shadow)", relight=res, n_clips=len(ds), n_drives=len(ds.drives),
                clip_len=clip_len, gains=args.gain_list, history=args.history_list, shadow_cover=args.shadow_cover)


def evaluate(model, args, device) -> dict:
    model.eval()
    log = MetricLog(align=args.align)
    gen = torch.Generator().manual_seed(args.seed)
    if args.mode == "clips":
        ds = DriveClips(args.data, args.split, args.clip_len, args.size, args.max_stride, args.p_revisit,
                        clips_per_epoch=args.n_clips, augment=None, seed=args.clip_seed)
        for i in range(len(ds)):
            c = ds[i]
            items = [{k: v[t] for k, v in c.items()} for t in range(args.clip_len)]
            run_sequence(model, items, args, device, log, gen)
        n = dict(n_clips=len(ds), n_drives=len(ds.drives))
    else:
        drives = split_drives(list_drives(args.data), args.split)
        if args.max_drives:
            drives = drives[: args.max_drives]
        for ddir in drives:
            seq = DriveSequence(ddir, args.size, args.stride)
            items = [seq[i] for i in range(len(seq))]
            run_sequence(model, items, args, device, log, gen, args.chunk)
            print(f"{os.path.basename(ddir)}: {len(items)} frames")
        n = dict(n_drives=len(drives))
    return dict(metrics=log.summary(), **n)


def main(argv=None):
    args = get_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = SimpleNamespace(**{**ck["args"], "vjepa_repo": args.vjepa_repo, "vjepa_ckpt": args.vjepa_ckpt})
    if args.encoder is not None and not ck["args"].get("dummy_backbone"):
        assert ck["args"].get("encoder", "vitl") == args.encoder, f"checkpoint was trained with {ck['args'].get('encoder', 'vitl')}, not {args.encoder}"
    torch.manual_seed(int(ck["args"].get("seed", 0)))                        # only matters for --dummy_backbone
    model = build_model(targs, device)
    model.load_trainable(ck["model"])
    if args.pose_warp:
        assert model.variant == "none", "--pose_warp is a baseline on top of the no-memory model"
    status = dict(complete=bool(ck.get("complete", False)), epoch=ck.get("epoch"), epochs=ck.get("epochs"))
    status["status"] = "FINAL" if status["complete"] else f"INCOMPLETE: stopped at epoch {(ck.get('epoch') or 0) + 1} of {ck.get('epochs')} ({ck.get('epoch')} finished)"
    print("checkpoint:", status["status"])
    if args.relight:
        if args.mode != "clips":
            raise SystemExit("--relight runs in clips mode")
        res = dict(ckpt=args.ckpt, step=ck["step"], **status, variant=model.variant, aligned=args.align, pose_warp=args.pose_warp,
                   oracle_write=args.oracle_write, pose_noise=[args.pose_noise_rot, args.pose_noise_trans],
                   k_memory_size=model.memory.size if model.variant == "K" else None, **evaluate_relight(model, args, device))
        json.dump(res, open(args.out, "w"), indent=1)
        print(res["label"], "|", res["status"], "| step", res["step"], "| variant", res["variant"], "| pose_warp", args.pose_warp,
              "| oracle_write", args.oracle_write)
        for hk, per in res["relight"].items():
            for gk, m in per.items():
                cells = "  ".join(f"{b} {m[b]['absrel']:.4f}" if b in m else f"{b} -" for b in ("synth", "synth_seen", "synth_never", "outside"))
                print(f"{hk:10s} {gk:12s} dark {m['dark_frac']:.2f}  {cells}")
        return
    if args.mode == "clips" and model.variant == "K" and model.memory.size < args.clip_len - 1:
        raise SystemExit("memory K would not see every earlier frame of the clip; use --clip_len <= K size + 1")
    res = dict(ckpt=args.ckpt, step=ck["step"], **status, variant=model.variant, mode=args.mode, aligned=args.align, pose_warp=args.pose_warp,
               oracle_write=args.oracle_write, pose_noise=[args.pose_noise_rot, args.pose_noise_trans],
               **evaluate(model, args, device))
    json.dump(res, open(args.out, "w"), indent=1)
    for b, m in res["metrics"].items():
        print(f"{b:13s} AbsRel {m['absrel']:.4f}  RMSE {m['rmse']:.3f} m  d1 {m['d1']:.3f}  SILog {m['silog']:.2f}  "
              f"({m['images']} images, {m['pixels']} pixels)")


if __name__ == "__main__":
    main()
