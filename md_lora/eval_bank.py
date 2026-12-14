#!/usr/bin/env python3
"""
TEST-TIME DIAGNOSTIC (no training): MELD-K with an extra memory of well-lit images ("image bank").

Idea from feedback: keep a separate set of well-lit images and use them as extra memory.
What this script does, and only this:

  * Bank: well-lit frames from TRAINING worlds only (never validation / test). "Well-lit" = the frame's
    lit share (frames.npz lit_frac) is in the top 20 % of all valid training frames. BANK_SIZE of them are
    drawn at random (seed 0). Each is encoded once with the K model's own encoder + memory projection.
  * Test: the same synthetic-shadow clips as `eval.py --relight` (same seed, same 300 clips, same gains).
    For the darkened last frame, K's memory holds its h earlier frames PLUS N_BANK bank images:
        none       h earlier frames only (must equal eval.py --relight; checked with --check_against)
        retrieved  + the N_BANK bank images most similar to the current (darkened) frame
                   (cosine similarity of the mean memory token)
        random     + N_BANK random bank images (control: is any gain from similarity or just more tokens?)
  * K holds at most 8 frames (it has 8 age slots), so the bank is used only where h + N_BANK <= 8,
    i.e. h = 1 and h = 3 with N_BANK = 4. Bank images get the oldest age slots.

Limits (say these in the paper):
  * K stores image tokens, not depth. So this tests "similar lit IMAGES as extra memory". The full idea
    (images + their depth) would need G, which needs the same place in one map, or a model trained with
    a bank. Both are future work.
  * K was never trained with bank images in its memory, so a weak result does not rule the idea out.
  * All settings below were fixed on Dec 11 before any result was seen. Do not tune them on results.

  python eval_bank.py --data DATA --ckpt RUNS/K/last.pt --out RUNS/K/relight_bank.json \
      --vjepa_repo ... --vjepa_ckpt ... --encoder vitb --check_against RUNS/K/relight_hist.json
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from meld.data import DriveClips, list_drives, load_frame, split_drives
from meld.geometry import drift_poses
from meld.memory import luminance
from meld.metrics import RelightLog, SeenTracker, darken, synthetic_shadow_mask
from meld.model import build_model

# ---- fixed Dec 11, before any result (do not change after seeing numbers) ----
BANK_SIZE = 1000          # bank images
LIT_QUANTILE = 0.8        # "well-lit" = lit share in the top 20 % of valid training frames
N_BANK = 4                # bank images added to memory
BANK_SEED = 0
CONDITIONS = ("none", "retrieved", "random")


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vjepa_repo", default="~/vjepa2")
    ap.add_argument("--vjepa_ckpt", default="~/vjepa2_1_vitl_dist_vitG_384.pt")
    ap.add_argument("--encoder", default=None)
    ap.add_argument("--size", type=int, default=384)
    # identical to eval.py --relight defaults and to the notebook (RELIGHT_CLIPS = 300, --history 1,3,7,15)
    ap.add_argument("--n_clips", type=int, default=300)
    ap.add_argument("--max_stride", type=int, default=16)
    ap.add_argument("--p_revisit", type=float, default=0.5)
    ap.add_argument("--clip_seed", type=int, default=2026)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gains", default="1,0.5,0.25,0.125,0.0625,0.03125,0")
    ap.add_argument("--clip_history", default="1,3,7,15", help="only sets the clip length, so the clips are the SAME as eval.py")
    ap.add_argument("--history", default="1,3", help="history lengths scored here (h + N_BANK must be <= 8)")
    ap.add_argument("--shadow_cover", type=float, default=0.4)
    ap.add_argument("--seen_prev_stride", type=int, default=1)
    ap.add_argument("--align", action="store_true")
    ap.add_argument("--bank_size", type=int, default=BANK_SIZE, help="test only; keep the default for real runs")
    ap.add_argument("--check_against", default=None, help="eval.py --relight json of the same checkpoint: 'none' must match it")
    return ap.parse_args(argv)


def tokens_of(model, images):
    """images [B,3,H,W] -> memory tokens [B,N,C], exactly what K.write stores."""
    levels, hw = model.backbone(images)
    return model.mem_proj(torch.cat(levels, dim=-1)), levels, hw


def describe(tok):
    return F.normalize(tok.float().mean(1), dim=-1)


@torch.no_grad()
def build_bank(model, args, device):
    drives = split_drives(list_drives(args.data), "train")
    cand = []
    for d in drives:
        f = np.load(os.path.join(d, "frames.npz"))
        for k in np.where(f["valid_frame"].astype(bool))[0]:
            cand.append((d, int(k), float(f["lit_frac"][k])))
    lit = np.array([c[2] for c in cand])
    thr = float(np.quantile(lit, LIT_QUANTILE))
    pool = [c for c in cand if c[2] >= thr]
    rng = np.random.default_rng(BANK_SEED)
    pick = sorted(rng.choice(len(pool), min(args.bank_size, len(pool)), replace=False).tolist())
    Ks = {}
    toks = []
    for s in range(0, len(pick), 16):
        imgs = []
        for i in pick[s:s + 16]:
            d, k, _ = pool[i]
            if d not in Ks:
                Ks[d] = np.load(os.path.join(d, "frames.npz"))["K"]
            imgs.append(torch.from_numpy(load_frame(d, k, Ks[d][k], args.size)["image"]).permute(2, 0, 1))
        tok, _, _ = tokens_of(model, torch.stack(imgs).to(device))
        toks.append(tok.half().cpu())
        print(f"\rbank: {min(s + 16, len(pick))}/{len(pick)} images encoded", end="", flush=True)
    print()
    toks = torch.cat(toks)
    info = dict(bank_size=len(pick), lit_quantile=LIT_QUANTILE, lit_frac_threshold=thr,
                bank_lit_frac_mean=float(np.mean([pool[i][2] for i in pick])), n_train_drives=len(drives),
                n_candidates=len(cand), bank_worlds=len({json.load(open(os.path.join(pool[i][0], "meta.json")))["world_id"] for i in pick}),
                frames=[f"{os.path.basename(pool[i][0])}/{pool[i][1]:06d}" for i in pick])
    return toks, describe(toks).to(device), info


@torch.no_grad()
def run_clip(model, items, args, device, logs, gen, seed, bank_tok, bank_desc, rng_clip):
    """Same as eval.run_relight (no pose-warp, no oracle), plus the bank conditions on the scored frame."""
    n = len(items)
    T_true = torch.stack([it["T_wc"] for it in items])
    T_model = drift_poses(T_true[None], 0.0, 0.0, gen)[0]
    images = torch.stack([it["image"] for it in items]).to(device)
    hist_levels, hw = model.backbone(images[:-1])
    last = items[-1]
    depth, shadow, K = last["depth"].to(device), last["shadow"].to(device), last["K"].to(device)
    H, W = depth.shape[-2:]
    mask = synthetic_shadow_mask(H, W, seed, args.shadow_cover).to(device)
    scored = mask & ~shadow & (depth > 0)
    dark = torch.stack([darken(images[-1], mask, g) for g in args.gain_list])
    dark_tok, dark_levels, _ = tokens_of(model, dark)
    lum = luminance(dark)
    sims = describe(dark_tok) @ bank_desc.T                                # [gains, bank]
    top = sims.topk(N_BANK, dim=1).indices.flip(1).cpu()                   # most similar gets the youngest bank age
    rand = [torch.from_numpy(rng_clip.choice(bank_tok.shape[0], N_BANK, replace=False)) for _ in args.gain_list]
    for h in args.history_list:
        state, tracker = model.init_state(1), SeenTracker(prev_stride=args.seen_prev_stride)
        for t in range(n - 1 - h, n - 1):
            it = items[t]
            d_t = it["depth"].to(device)
            frame = dict(image=images[t:t + 1], K=it["K"].to(device)[None], T_wc=T_model[t][None].to(device), t=t - (n - 1 - h))
            _, state = model.step([l[t:t + 1] for l in hist_levels], hw, frame, state)
            tracker.update(d_t, it["shadow"].to(device), it["K"].to(device), T_true[t].to(device))
        seen = tracker.update(depth, scored, K, T_true[-1].to(device))
        for gi, g in enumerate(args.gain_list):
            frame = dict(image=dark[gi:gi + 1], K=K[None], T_wc=T_model[-1][None].to(device), t=h)
            for cond in CONDITIONS:
                if cond == "none":
                    bank = []
                else:
                    idx = top[gi] if cond == "retrieved" else rand[gi]
                    bank = [bank_tok[int(j)][None].to(device=device, dtype=state[0].dtype) for j in idx]
                st = bank + copy.deepcopy(state)                           # bank first = oldest age slots
                assert len(st) <= model.memory.size
                out, _ = model.step([l[gi:gi + 1] for l in dark_levels], hw, dict(frame), st)
                logs[(cond, h, g)].add(torch.exp(out["log_depth"])[0], depth, mask, scored, seen, lum[gi])


def main(argv=None):
    args = get_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = SimpleNamespace(**{**ck["args"], "vjepa_repo": args.vjepa_repo, "vjepa_ckpt": args.vjepa_ckpt})
    if args.encoder is not None and not ck["args"].get("dummy_backbone"):
        assert ck["args"].get("encoder", "vitl") == args.encoder, "checkpoint encoder does not match --encoder"
    torch.manual_seed(int(ck["args"].get("seed", 0)))
    model = build_model(targs, device)
    model.load_trainable(ck["model"])
    model.eval()
    assert model.variant == "K", "the image bank test is for MELD-K (it stores image tokens)"
    status = "FINAL" if ck.get("complete") else f"INCOMPLETE: stopped at epoch {(ck.get('epoch') or 0) + 1} of {ck.get('epochs')} ({ck.get('epoch')} finished)"
    print("checkpoint:", status)
    args.gain_list = [float(x) for x in args.gains.split(",")]
    args.history_list = sorted(int(x) for x in args.history.split(","))
    assert max(args.history_list) + N_BANK <= model.memory.size, f"K holds {model.memory.size} frames: history + {N_BANK} bank images must fit"
    clip_len = max(int(x) for x in args.clip_history.split(",")) + 1
    assert clip_len > max(args.history_list)

    bank_tok, bank_desc, bank_info = build_bank(model, args, device)
    logs = {(c, h, g): RelightLog(align=args.align) for c in CONDITIONS for h in args.history_list for g in args.gain_list}
    gen = torch.Generator().manual_seed(args.seed)
    ds = DriveClips(args.data, "val", clip_len, args.size, args.max_stride, args.p_revisit,
                    clips_per_epoch=args.n_clips, augment=None, seed=args.clip_seed)
    val_worlds = {json.load(open(os.path.join(d.dir, "meta.json")))["world_id"] for d in ds.drives}
    bank_world_ids = {f.split("_d")[0] for f in bank_info["frames"]}
    assert not (val_worlds & bank_world_ids), "bank must not contain validation worlds"
    for i in range(len(ds)):
        c = ds[i]
        items = [{k: v[t] for k, v in c.items()} for t in range(clip_len)]
        run_clip(model, items, args, device, logs, gen, args.clip_seed * 100003 + i, bank_tok, bank_desc,
                 np.random.default_rng([BANK_SEED, i]))
        print(f"\rclips: {i + 1}/{len(ds)}", end="", flush=True)
    print()
    res = {c: {f"history{h}": {f"gain{g:g}": logs[(c, h, g)].summary() for g in args.gain_list} for h in args.history_list}
           for c in CONDITIONS}
    out = dict(label="TEST-TIME DIAGNOSTIC: MELD-K + bank of well-lit training images (K never trained with a bank). SYNTHETIC SHADOW.",
               ckpt=args.ckpt, step=ck.get("step"), status=status, complete=bool(ck.get("complete")), n_bank=N_BANK,
               bank={k: v for k, v in bank_info.items() if k != "frames"}, bank_frames=bank_info["frames"],
               n_clips=len(ds), clip_len=clip_len, gains=args.gain_list, history=args.history_list, aligned=args.align,
               shadow_cover=args.shadow_cover, results=res)
    if args.check_against and os.path.isfile(args.check_against):
        ref = json.load(open(args.check_against))["relight"]
        diff = max(abs(res["none"][hk][gk][b]["absrel"] - ref[hk][gk][b]["absrel"])
                   for hk in res["none"] for gk in res["none"][hk] for b in res["none"][hk][gk]
                   if isinstance(res["none"][hk][gk][b], dict) and b in ref.get(hk, {}).get(gk, {}))
        out["check_none_vs_eval_py_max_absrel_diff"] = diff
        print(f"check: 'none' vs eval.py, largest AbsRel difference {diff:.2e} (should be ~0)")
    json.dump(out, open(args.out, "w"), indent=1)
    print(out["label"], "|", status)
    print(f"bank: {bank_info['bank_size']} images from {bank_info['bank_worlds']} training worlds, lit share >= {bank_info['lit_frac_threshold']:.2f}")
    print("AbsRel on darkened pixels (synth), lower is better")
    for h in args.history_list:
        for g in args.gain_list:
            cells = "  ".join(f"{c} {res[c][f'history{h}'][f'gain{g:g}']['synth']['absrel']:.4f}" for c in CONDITIONS
                              if "synth" in res[c][f"history{h}"][f"gain{g:g}"])
            print(f"history{h:<3d} gain{g:<8g} {cells}")


if __name__ == "__main__":
    main()
