#!/usr/bin/env python3
"""
Train one MELD variant.

  # 1) baseline: frozen V-JEPA 2.1 + depth head, no memory
  python train.py --data /data/MELD-LunarDrives --out runs/none --variant none \
      --vjepa_repo ~/vjepa2 --vjepa_ckpt ~/vjepa2_1_vitl_dist_vitG_384.pt

  # 2) the two memories of the plan, each starting from the trained baseline head
  python train.py --data /data/MELD-LunarDrives --out runs/G --variant G --init_from runs/none/last.pt ...
  python train.py --data /data/MELD-LunarDrives --out runs/K --variant K --init_from runs/none/last.pt ...

  # LoRA on the last 8 encoder blocks:  add  --lora_rank 8
  # code check without V-JEPA and without a GPU:  add  --dummy_backbone --epochs 1 --max_steps 20 --batch 1

Defaults follow the research plan: AdamW, lr 5e-4 (head + memory) and 1e-4 (LoRA), cosine schedule,
4 clips x 8 frames, fp32, SiLog (0.85) + gradient loss, shadow pixels weighted 2x.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader

from meld.augment import PhotometricAugment
from meld.data import DriveClips, EpochClips
from meld.geometry import drift_poses
from meld.losses import meld_loss
from meld.metrics import depth_errors
from meld.model import build_model


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="none", choices=["none", "L", "K", "G", "P"])
    ap.add_argument("--head", default="dpt", choices=["dpt", "linear"])
    ap.add_argument("--vjepa_repo", default="~/vjepa2")
    ap.add_argument("--vjepa_ckpt", default="~/vjepa2_1_vitl_dist_vitG_384.pt")
    ap.add_argument("--encoder", default="vitl", choices=["vitl", "vitb"], help="V-JEPA 2.1 ViT-L (304M) or ViT-B (86M)")
    ap.add_argument("--dummy_backbone", action="store_true", help="tiny random encoder, for code checks only")
    ap.add_argument("--lora_rank", type=int, default=0)
    ap.add_argument("--lora_blocks", type=int, default=8)
    ap.add_argument("--amp", default="none", choices=["none", "bf16", "fp16"],
                    help="run the frozen encoder in lower precision (faster); use the same value for every model")
    ap.add_argument("--mem_dim", type=int, default=256)
    ap.add_argument("--canon_focal", type=float, default=384.0)
    ap.add_argument("--init_from", default="", help="checkpoint of a trained model (e.g. the baseline) to start from")
    ap.add_argument("--epochs", type=int, default=4,
                    help="REAL epochs: in each epoch every valid training frame is a loss target exactly once")
    ap.add_argument("--max_steps", type=int, default=0,
                    help="speed / memory test only: stop after this many steps. The run is then INCOMPLETE.")
    ap.add_argument("--save_minutes", type=float, default=20.0, help="also save every N minutes (mid-epoch)")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--clip_len", type=int, default=8)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--max_stride", type=int, default=16)
    ap.add_argument("--p_revisit", type=float, default=0.5)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr_lora", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--clip_grad", type=float, default=1.0)
    ap.add_argument("--shadow_weight", type=float, default=2.0)
    ap.add_argument("--no_augment", action="store_true")
    ap.add_argument("--pose_noise_rot", type=float, default=0.0, help="deg per step (G / P robustness training)")
    ap.add_argument("--pose_noise_trans", type=float, default=0.0, help="fraction of the distance moved per step")
    ap.add_argument("--val_clips", type=int, default=64)
    ap.add_argument("--split", default="train", help="train (default) or all (tiny test sets with one world)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log_every", type=int, default=20)
    return ap.parse_args(argv)


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    rows = {"all": [], "shadow": []}
    for batch in loader:
        b = {k: v.to(device) for k, v in batch.items()}
        pred = torch.exp(model(b["image"], b["K"], b["T_wc"])["log_depth"])
        for i in range(pred.shape[0]):
            for name, m in (("all", b["depth"][i] > 0), ("shadow", b["shadow"][i] & (b["depth"][i] > 0))):
                e = depth_errors(pred[i], b["depth"][i], m)
                if e:
                    rows[name].append(e["absrel"])
    model.train()
    return {k: (sum(v) / len(v) if v else float("nan")) for k, v in rows.items()}


def main(argv=None):
    args = get_args(argv)
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(args.out, exist_ok=True)
    model = build_model(args, device)
    if args.variant == "K" and model.memory.size < args.clip_len - 1:
        raise SystemExit(f"memory K keeps {model.memory.size} frames but clips have {args.clip_len}: K would not see "
                         f"every earlier frame that G sees, so the comparison would be unfair")
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_all = sum(p.numel() for p in model.parameters())
    print(f"variant {args.variant} | trainable {n_train / 1e6:.2f} M of {n_all / 1e6:.2f} M parameters | device {device}")

    aug = None if args.no_augment else PhotometricAugment()
    train_set = EpochClips(args.data, args.split, args.clip_len, args.size, args.max_stride, args.p_revisit,
                           epochs=args.epochs, augment=aug, seed=args.seed)
    val_split = "val" if args.split == "train" else "all"
    val_set = DriveClips(args.data, val_split, args.clip_len, args.size, args.max_stride, args.p_revisit,
                         clips_per_epoch=args.val_clips, augment=None, seed=12345)
    val_loader = DataLoader(val_set, batch_size=args.batch, num_workers=args.workers)
    batches = [[list(range(i, min(i + args.batch, len(p)))) for i in range(0, len(p), args.batch)] for p in train_set.plans]
    total_steps = sum(len(b) for b in batches)
    plan_hash = train_set.plan_hash()
    stats = [train_set.epoch_stats(e) for e in range(args.epochs)]
    for st in stats:
        assert st["never"] == 0 and st["more_than_once"] == 0 and st["not_valid_but_target"] == 0, f"epoch plan broken: {st}"
    json.dump(dict(epochs=args.epochs, steps_per_epoch=[len(b) for b in batches], total_steps=total_steps,
                   plan_hash=plan_hash, stats=stats), open(os.path.join(args.out, "epoch_plan.json"), "w"), indent=1)
    print(f"{len(train_set.drives)} training drives, {len(val_set.drives)} validation drives | {args.epochs} epochs = "
          f"{total_steps} steps ({[len(b) for b in batches]} per epoch) | every valid training frame is a target exactly "
          f"once per epoch ({stats[0]['valid_frames']} frames) | plan {plan_hash}")

    opt = torch.optim.AdamW(model.param_groups(args.lr_lora, args.lr, args.weight_decay))
    base_lrs = [g["lr"] for g in opt.param_groups]
    sched = lambda s: min(1.0, (s + 1) / max(1, args.warmup)) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps)))
    gen = torch.Generator().manual_seed(args.seed + 1)

    step, epoch, pos, last = 0, 0, 0, os.path.join(args.out, "last.pt")
    if os.path.exists(last):                                               # resume exactly where the last save was
        ck = torch.load(last, map_location="cpu", weights_only=False)
        for k, v in (("epochs", args.epochs), ("total_steps", total_steps), ("plan_hash", plan_hash)):
            assert ck[k] == v, f"cannot resume: {k} is {v} now but {ck[k]} in the saved run. That would be a different experiment."
        model.load_trainable(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, epoch, pos = ck["step"], ck["epoch"], ck["pos"]
        torch.set_rng_state(ck["rng"]["torch"]); gen.set_state(ck["rng"]["gen"])
        if torch.cuda.is_available() and ck["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state_all(ck["rng"]["cuda"])
        if epoch >= args.epochs:
            print(f"{last} already finished all {args.epochs} epochs ({step} steps)")
        else:
            print(f"resumed from {last}: epoch {epoch + 1} of {args.epochs}, batch {pos} of {len(batches[epoch])}, step {step} of {total_steps}")
    elif args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        assert ck.get("complete", False), f"{args.init_from} is not a finished run: refusing to start from it"
        own = model.trainable_state_dict()
        sd = {k: v for k, v in ck["model"].items() if k in own and own[k].shape == v.shape}
        missing = model.load_trainable(sd, allow_missing=True)
        print(f"initialised {len(sd)} tensors from {args.init_from}; {len(missing)} new tensors start fresh")
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=1)

    def save(complete: bool):
        rng = dict(torch=torch.get_rng_state(), gen=gen.get_state(),
                   cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
        # Write to a temporary file, then rename: a disconnect during the write keeps the previous last.pt.
        torch.save(dict(model=model.trainable_state_dict(), opt=opt.state_dict(), step=step, epoch=epoch, pos=pos,
                        epochs=args.epochs, total_steps=total_steps, plan_hash=plan_hash, rng=rng, seed=args.seed,
                        complete=complete, config=model.config, args=vars(args)), last + ".tmp")
        os.replace(last + ".tmp", last)

    model.train()
    t0, t_save, log = time.time(), time.time(), open(os.path.join(args.out, "log.jsonl"), "a")
    stopped = False
    while epoch < args.epochs and not stopped:
        train_set.set_epoch(epoch)
        loader = DataLoader(train_set, batch_sampler=batches[epoch][pos:], num_workers=args.workers)
        for batch in loader:
            b = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            poses = drift_poses(b["T_wc"], args.pose_noise_rot, args.pose_noise_trans, gen)
            for g, base in zip(opt.param_groups, base_lrs):
                g["lr"] = base * sched(step)
            out = model(b["image"], b["K"], poses)
            terms = meld_loss(out, b["depth"], b["shadow"], args.shadow_weight)
            if not torch.isfinite(terms["total"]):
                raise RuntimeError(f"loss is not finite at step {step}: { {k: float(v) for k, v in terms.items()} }")
            opt.zero_grad(set_to_none=True)
            terms["total"].backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], args.clip_grad)
            opt.step()
            step += 1; pos += 1
            if step % args.log_every == 0 or step == 1:
                row = dict(step=step, epoch=epoch + 1, lr=opt.param_groups[0]["lr"], sec=round(time.time() - t0, 1),
                           **{k: round(float(v.detach()), 5) for k, v in terms.items()})
                print(json.dumps(row)); log.write(json.dumps(row) + "\n"); log.flush()
            if args.max_steps and step >= args.max_steps and pos < len(batches[epoch]):
                stopped = True
                break
            if pos < len(batches[epoch]) and time.time() - t_save > 60 * args.save_minutes:
                save(False); t_save = time.time()
        if stopped:
            break
        epoch, pos = epoch + 1, 0
        # validation worlds, for the learning curve only: nothing is selected with it, the last epoch is the result
        val = validate(model, val_loader, device)
        row = dict(step=step, epoch_done=epoch, val_absrel=val["all"], val_absrel_shadow=val["shadow"])
        print(json.dumps(row)); log.write(json.dumps(row) + "\n"); log.flush()
        save(epoch == args.epochs); t_save = time.time()
        if args.max_steps and step >= args.max_steps and epoch < args.epochs:
            stopped = True
    if stopped and pos > 0:
        save(False)
        print(f"INCOMPLETE: stopped at epoch {epoch + 1} of {args.epochs} ({epoch} finished; step {step} of {total_steps}, --max_steps)")
    else:
        print("done:", last, f"({args.epochs} of {args.epochs} epochs, {step} steps)")


if __name__ == "__main__":
    main()
