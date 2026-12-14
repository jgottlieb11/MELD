"""
Tests of the MELD model code. Runs on a CPU in a few minutes.

    python tests/test_meld.py                       # everything that needs no V-JEPA code
    python tests/test_meld.py --vjepa_repo ~/vjepa2 # also build the real ViT-L (random weights) and test it

The data come from the same simulator stand-in as tests/test_omnilrs_pipeline.py, pushed through the real
converter, so these tests also prove that the converter's files and the model's geometry agree.
"""
import argparse
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import test_omnilrs_pipeline as sim  # noqa: E402
import eval as meld_eval  # noqa: E402
import train as meld_train  # noqa: E402
from meld.augment import PhotometricAugment  # noqa: E402
from meld.backbone import DummyBackbone  # noqa: E402
from meld.data import DriveClips, DriveSequence, list_drives  # noqa: E402
from meld.geometry import drift_poses, project, unproject, world_to_camera  # noqa: E402
from meld.lora import LoRAQKV, add_lora, merge_lora  # noqa: E402
from meld.losses import meld_loss  # noqa: E402
from meld.metrics import MetricLog, SeenTracker, depth_errors  # noqa: E402
from meld.model import MELD  # noqa: E402

VARIANTS = ("L", "K", "G", "P")
SMALL = dict(head_kwargs=dict(features=32, out_channels=(32, 32, 64, 64)), mem_dim=32)


def small_model(variant, seed=0, **mem_kwargs):
    torch.manual_seed(seed)
    return MELD(DummyBackbone(), variant=variant, mem_kwargs=mem_kwargs, **SMALL)


def make_dataset(root):
    sess, _, _ = sim.write_raw_session(root)
    out = os.path.join(root, "dataset")
    sim.cd.convert_session(sess, out, verbose=False)
    return out


def clip_batch(data, n=2, clip_len=6, seed=0):
    ds = DriveClips(data, "all", clip_len=clip_len, size=96, max_stride=3, p_revisit=1.0, clips_per_epoch=n, seed=seed)
    items = [ds[i] for i in range(n)]
    return {k: torch.stack([it[k] for it in items]) for k in items[0]}


# ------------------------------------------------------------------------------------------------ tests
def test_geometry():
    torch.manual_seed(0)
    B, H, W = 2, 12, 16
    depth = torch.rand(B, 1, H, W) * 5 + 0.5
    K = torch.tensor([[20.0, 0, 8.0], [0, 22.0, 6.0], [0, 0, 1]]).repeat(B, 1, 1)
    T = torch.eye(4).repeat(B, 1, 1)
    T[:, :3, :3] = torch.linalg.qr(torch.randn(B, 3, 3))[0]
    T[:, :3, 3] = torch.randn(B, 3)
    pts = unproject(depth, K, T)
    for b in range(B):
        u, v, z = project(world_to_camera(pts[b].reshape(-1, 3), T[b]), K[b])
        assert torch.allclose(z.view(H, W), depth[b, 0], atol=1e-4)
        assert torch.allclose(u.view(H, W)[0], torch.arange(W) + 0.5, atol=1e-3)
        assert torch.allclose(v.view(H, W)[:, 0], torch.arange(H) + 0.5, atol=1e-3)
    Tc = torch.eye(4).repeat(1, 5, 1, 1)
    Tc[0, :, 0, 3] = torch.arange(5.0)
    Td = drift_poses(Tc, 0.5, 0.05, torch.Generator().manual_seed(0))
    assert torch.equal(Td[0, 0], Tc[0, 0]) and not torch.allclose(Td[0, 4], Tc[0, 4])
    assert torch.allclose(Td[0, :, :3, :3] @ Td[0, :, :3, :3].transpose(1, 2), torch.eye(3).expand(5, 3, 3), atol=1e-5)
    assert drift_poses(Tc, 0, 0) is Tc
    print("  geometry ok")


def test_lora_toy():
    class Attn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = torch.nn.Linear(16, 48)

    class Blk(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = Attn()

    enc = torch.nn.Module()
    enc.blocks = torch.nn.ModuleList(Blk() for _ in range(4))
    x = torch.randn(3, 5, 16)
    ref = [b.attn.qkv(x) for b in enc.blocks]
    assert add_lora(enc, 4, 2) == [2, 3]
    assert not isinstance(enc.blocks[1].attn.qkv, LoRAQKV)
    for i in (2, 3):
        m = enc.blocks[i].attn.qkv
        assert torch.equal(m(x), ref[i]), "LoRA must not change the output before training"
        torch.nn.init.normal_(m.B_q.weight, std=0.1); torch.nn.init.normal_(m.B_v.weight, std=0.1)
        out = m(x)
        assert torch.allclose(out[..., 16:32], ref[i][..., 16:32]), "the key part must stay untouched"
        assert not torch.allclose(out[..., :16], ref[i][..., :16]) and not torch.allclose(out[..., 32:], ref[i][..., 32:])
        assert not m.qkv.weight.requires_grad and m.A_q.weight.requires_grad
    before = [enc.blocks[i].attn.qkv(x) for i in (2, 3)]
    merge_lora(enc)
    for j, i in enumerate((2, 3)):
        assert isinstance(enc.blocks[i].attn.qkv, torch.nn.Linear)
        assert torch.allclose(enc.blocks[i].attn.qkv(x), before[j], atol=1e-5), "merged LoRA must give the same output"
    print("  LoRA (toy attention) ok")


def test_start_equal_to_baseline(data):
    b = clip_batch(data)
    base = small_model("none")
    base.eval()
    with torch.no_grad():
        ref = base(b["image"], b["K"], b["T_wc"])
    for v in VARIANTS:
        m = small_model(v, conf_thresh=0.0, lit_thresh=0.0)
        m.load_trainable(base.trainable_state_dict(), allow_missing=True)
        m.eval()
        with torch.no_grad():
            out = m(b["image"], b["K"], b["T_wc"])
        assert torch.equal(out["conf_logit"], ref["conf_logit"]), v
        if v == "G":
            assert torch.equal(out["log_depth_img"], ref["log_depth"]), "G's image branch must start as the baseline"
            assert torch.equal(out["log_depth"][:, 0], ref["log_depth"][:, 0]), "empty memory must change nothing"
            assert "hint_mask" in out["frames"][-1] and out["frames"][-1]["hint_mask"].sum() > 0
            gate = out["frames"][-1]["gate"]
            assert float(gate.max()) < 0.2, "the depth gate starts small"
        else:
            assert torch.equal(out["log_depth"], ref["log_depth"]), f"{v} must start exactly as the baseline"
    print("  every memory starts from the baseline's predictions")


def test_gradients(data):
    b = clip_batch(data)
    for v in ("none",) + VARIANTS:
        m = small_model(v, conf_thresh=0.0, lit_thresh=0.0)
        if v != "none":
            for inj in m.head.inject:                                      # open the zero-initialised doors
                torch.nn.init.normal_(inj.weight, std=0.05)
        m.train()
        out = m(b["image"], b["K"], b["T_wc"])
        assert out["log_depth"].shape == b["depth"].shape
        terms = meld_loss(out, b["depth"], b["shadow"])
        assert torch.isfinite(terms["total"])
        terms["total"].backward()
        dead = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0)]
        assert not dead, f"{v}: parameters without gradient: {dead}"
        assert all(p.grad is None for p in m.backbone.parameters()), "frozen encoder must receive no gradient"
        n = sum(p.numel() for p in m.parameters() if p.requires_grad)
        print(f"    {v:4s} loss {float(terms['total']):.3f}  all {n} trainable parameters receive gradient")
    print("  gradients ok")


def test_g_geometry_and_shadow_physics(data):
    """Write TRUE depth into memory G, render it into later frames, compare with those frames' true depth."""
    errs, cover = [], {0: [], 1: []}
    seen_frac = {0: [], 1: []}
    for ddir in list_drives(data):
        seq = DriveSequence(ddir, size=96)
        m = small_model("G", voxel=0.03)
        m.eval()
        state, tracker = m.init_state(1), SeenTracker()
        for i in range(len(seq)):
            it = seq[i]
            frame = dict(image=it["image"][None], K=it["K"][None], T_wc=it["T_wc"][None], t=i)
            with torch.no_grad():
                levels, hw = m.backbone(frame["image"])
                out, state = m.step(levels, hw, frame, state, write_depth=it["depth"][None])
            seen = tracker.update(it["depth"], it["shadow"], it["K"], it["T_wc"])
            if "hint_depth" not in out:
                continue
            r = out["hint_depth"].shape[-1]
            s = 96 // r
            gt = it["depth"][0, s // 2::s, s // 2::s]
            # render pixels that are shadow together with all their neighbours (well inside a shadow)
            sh = torch.nn.functional.avg_pool2d(it["shadow"][None].float(), s)
            sh = (-torch.nn.functional.max_pool2d(-sh, 3, 1, 1))[0, 0] == 1
            hd, hm = out["hint_depth"][0, 0], out["hint_mask"][0, 0] > 0
            ok = hm & (gt > 0)
            if ok.sum() > 20:
                errs.append(float(((hd[ok] - gt[ok]).abs() / gt[ok]).median()))
            leg = int(it["leg"])
            if (sh & (gt > 0)).sum() > 20:
                cover[leg].append(float((hm & sh & (gt > 0)).sum() / (sh & (gt > 0)).sum()))
                seen_frac[leg].append(float((seen & it["shadow"]).sum() / it["shadow"].sum().clamp(min=1)))
    e = float(np.median(errs))
    print(f"  remembered depth rendered into later frames: median error {e:.4f} ({len(errs)} frames)")
    assert e < 0.02, "memory G's geometry does not match the dataset's depth / pose / intrinsics"
    c0, c1 = float(np.mean(cover[0])), float(np.mean(cover[1]))
    s0, s1 = float(np.mean(seen_frac[0])), float(np.mean(seen_frac[1]))
    print(f"  shadow pixels 'seen lit before' (labels): first pass {s0:.1%}, second pass (sun moved) {s1:.1%}")
    print(f"  deep-shadow area that memory G covers:    first pass {c0:.1%}, second pass (sun moved) {c1:.1%}")
    assert s0 < 0.02 and s1 > 0.05, "with a fixed sun no shadow pixel can have been lit earlier"
    assert c1 > c0


def test_metrics_and_augment(data):
    gt = torch.rand(1, 32, 32) * 5 + 1
    e = depth_errors(gt.clone(), gt, torch.ones_like(gt, dtype=torch.bool))
    assert e["absrel"] == 0 and e["d1"] == 1 and e["rmse"] == 0 and e["silog"] < 1e-6
    e = depth_errors(gt * 1.1, gt, torch.ones_like(gt, dtype=torch.bool))
    assert abs(e["absrel"] - 0.1) < 1e-6 and e["silog"] < 1e-4, "a pure scale error has AbsRel 0.1 and SILog 0"
    log = MetricLog()
    sh = torch.zeros_like(gt, dtype=torch.bool); sh[:, :16] = True
    seen = torch.zeros_like(sh); seen[:, :8] = True
    log.add(gt * 1.1, gt, sh, seen)
    s = log.summary()
    assert set(s) == {"all", "lit", "shadow", "shadow_seen", "shadow_never"}
    assert s["shadow_seen"]["pixels"] + s["shadow_never"]["pixels"] == s["shadow"]["pixels"]
    b = clip_batch(data, n=1)
    aug = PhotometricAugment()
    a1 = aug(b["image"][0], torch.Generator().manual_seed(1))
    a2 = aug(b["image"][0], torch.Generator().manual_seed(1))
    assert torch.equal(a1, a2) and a1.shape == b["image"][0].shape and 0 <= float(a1.min()) and float(a1.max()) <= 1
    assert not torch.equal(a1, aug(b["image"][0], torch.Generator().manual_seed(2)))
    from meld.metrics import align_affine
    assert torch.allclose(align_affine(gt * 0.5 + 0.3, gt), gt, atol=1e-4), "alignment must undo scale + shift"
    la = MetricLog(align=True); la.add(gt * 0.5 + 0.3, gt, sh, seen)
    assert la.summary()["all"]["absrel"] < 1e-4
    print("  metrics and augmentation ok")


def test_train_and_eval(data, root):
    common = ["--data", data, "--dummy_backbone", "--size", "96", "--batch", "2", "--clip_len", "8", "--max_stride", "3",
              "--workers", "0", "--split", "all", "--val_clips", "4", "--warmup", "5", "--log_every", "10"]
    run = os.path.join(root, "runs")
    # baseline: the loss must go down
    out = os.path.join(run, "none")
    # stop early on purpose (INCOMPLETE), then resume to the end of the planned epochs
    meld_train.main(common + ["--out", out, "--variant", "none", "--epochs", "6", "--no_augment", "--max_steps", "10"])
    assert not torch.load(os.path.join(out, "last.pt"), weights_only=False)["complete"]
    meld_train.main(common + ["--out", out, "--variant", "none", "--epochs", "6", "--no_augment"])
    rows = [json.loads(l) for l in open(os.path.join(out, "log.jsonl"))]
    val = [r for r in rows if "val_absrel" in r][-1]
    first = [r for r in rows if "total" in r][0]["total"]
    assert os.path.exists(os.path.join(out, "last.pt"))
    ck = torch.load(os.path.join(out, "last.pt"), weights_only=False)
    assert ck["complete"] and ck["epoch"] == 6
    last = [json.loads(l) for l in open(os.path.join(out, "log.jsonl")) if "total" in l][-1]["total"]
    print(f"  baseline: loss {first:.3f} -> {last:.3f} in 6 epochs ({ck['step']} steps), val AbsRel {val['val_absrel']:.3f}")
    assert last < 0.7 * first, "training does not reduce the loss"
    ev = ["--data", data, "--split", "all", "--size", "96", "--n_clips", "12", "--clip_len", "6", "--max_stride", "3"]
    meld_eval.main(ev + ["--ckpt", os.path.join(out, "last.pt"), "--out", os.path.join(out, "eval.json")])
    meld_eval.main(ev + ["--ckpt", os.path.join(out, "last.pt"), "--out", os.path.join(out, "warp.json"), "--pose_warp"])
    meld_eval.main(ev + ["--ckpt", os.path.join(out, "last.pt"), "--out", os.path.join(out, "drives.json"), "--mode", "drives"])
    meld_eval.main(ev + ["--ckpt", os.path.join(out, "last.pt"), "--out", os.path.join(out, "aligned.json"), "--align"])
    base = json.load(open(os.path.join(out, "eval.json")))["metrics"]
    al = json.load(open(os.path.join(out, "aligned.json")))["metrics"]
    assert al["all"]["rmse"] <= base["all"]["rmse"] + 1e-9, "a least-squares fit can only lower each image's RMSE"
    assert set(base) == {"all", "lit", "shadow", "shadow_seen", "shadow_never"}, "clips must contain seen-lit shadow pixels"
    again = json.load(open(os.path.join(out, "eval.json")))
    meld_eval.main(ev + ["--ckpt", os.path.join(out, "last.pt"), "--out", os.path.join(out, "eval2.json")])
    assert json.load(open(os.path.join(out, "eval2.json")))["metrics"] == again["metrics"], "evaluation must be repeatable"
    # every memory: start from the baseline, train with augmentation and pose noise, evaluate
    for v in VARIANTS:
        o = os.path.join(run, v)
        meld_train.main(common + ["--out", o, "--variant", v, "--epochs", "1", "--max_steps", "6", "--init_from", os.path.join(out, "last.pt"),
                                  "--pose_noise_rot", "0.1", "--pose_noise_trans", "0.02"])
        meld_eval.main(ev + ["--ckpt", os.path.join(o, "last.pt"), "--out", os.path.join(o, "eval.json"),
                             "--pose_noise_rot", "0.1", "--pose_noise_trans", "0.02"])
        m = json.load(open(os.path.join(o, "eval.json")))["metrics"]
        assert np.isfinite(m["all"]["absrel"])
    print("  train -> resume -> eval works for none, L, K, G, P and the pose-warp baseline")


def test_real_vjepa(repo, data):
    from meld.backbone import VJEPA21Backbone
    torch.manual_seed(0)
    bb = VJEPA21Backbone(repo, None)
    n = sum(p.numel() for p in bb.encoder.parameters())
    assert not any(p.requires_grad for p in bb.parameters())
    x = torch.rand(1, 3, 384, 384)
    levels, hw = bb(x)
    assert hw == (24, 24) and len(levels) == 4 and all(l.shape == (1, 576, 1024) for l in levels), [l.shape for l in levels]
    assert not levels[0].requires_grad
    print(f"  V-JEPA 2.1 ViT-L built: {n / 1e6:.2f} M parameters, 4 levels of {tuple(levels[0].shape)}, frozen")
    assert abs(n / 1e6 - 304.68) < 0.5, n
    # LoRA on the real attention: identical at start, 8 blocks, only LoRA trainable, merge gives the same output
    ids = add_lora(bb.encoder, 8, 8)
    bb.lora_rank = 8
    assert ids == list(range(16, 24))
    lv2, _ = bb(x)
    assert all(torch.equal(a, b) for a, b in zip(levels, lv2)), "LoRA changed the encoder output before training"
    tr = [n_ for n_, p in bb.named_parameters() if p.requires_grad]
    n_lora = sum(p.numel() for p in bb.parameters() if p.requires_grad)
    assert all(any(k in n_ for k in (".A_q.", ".B_q.", ".A_v.", ".B_v.")) for n_ in tr) and n_lora == 8 * 4 * 8 * 1024
    for i in ids:
        torch.nn.init.normal_(bb.encoder.blocks[i].attn.qkv.B_q.weight, std=0.02)
        torch.nn.init.normal_(bb.encoder.blocks[i].attn.qkv.B_v.weight, std=0.02)
    with torch.no_grad():
        lv3, _ = bb(x)
    assert not torch.allclose(lv3[3], levels[3]) and torch.equal(lv3[1], levels[1]), "LoRA must only touch blocks 16-23"
    print(f"  LoRA rank 8 on blocks 16-23: {n_lora} trainable parameters, exact at start, earlier blocks untouched")
    # one real training step per variant (1 clip x 2 frames, 384 px)
    b = clip_batch(data, n=1, clip_len=2)
    up = lambda t, mode: torch.nn.functional.interpolate(t.flatten(0, 1).float(), size=384, mode=mode).unflatten(0, t.shape[:2])
    img, dep, sh = up(b["image"], "bilinear"), up(b["depth"], "nearest"), up(b["shadow"], "nearest") > 0
    K = b["K"].clone(); K[..., :2, :] *= 4
    for v in ("none",) + VARIANTS:
        m = MELD(bb, variant=v, mem_kwargs=dict(conf_thresh=0.0))
        if v != "none":
            for inj in m.head.inject:
                torch.nn.init.normal_(inj.weight, std=0.05)
        m.train()
        assert not bb.encoder.training
        opt = torch.optim.AdamW(m.param_groups(1e-4, 5e-4))
        out = m(img, K, b["T_wc"])
        terms = meld_loss(out, dep, sh)
        terms["total"].backward()
        dead = [n_ for n_, p in m.named_parameters() if p.requires_grad and (p.grad is None or float(p.grad.abs().sum()) == 0)]
        assert not dead, f"{v}: no gradient for {dead[:6]}"
        assert all(p.grad is None for n_, p in bb.named_parameters() if not p.requires_grad)
        opt.step()
        n_new = sum(p.numel() for n_, p in m.named_parameters() if p.requires_grad and not n_.startswith("backbone."))
        print(f"    {v:4s} head+memory {n_new / 1e6:6.2f} M trainable (+ {n_lora / 1e6:.2f} M LoRA), loss {float(terms['total']):.3f}, "
              f"output {tuple(out['log_depth'].shape)}")
        opt.zero_grad(set_to_none=True)
    merge_lora(bb.encoder)
    print("  real V-JEPA 2.1 architecture: forward, backward and one optimiser step ok for every variant")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--vjepa_repo", default="")
    args = ap.parse_args()
    root = tempfile.mkdtemp(prefix="meld_test_")
    try:
        print("building a small synthetic dataset through the real converter ...")
        data = make_dataset(root)
        print("test_geometry"); test_geometry()
        print("test_lora_toy"); test_lora_toy()
        print("test_start_equal_to_baseline"); test_start_equal_to_baseline(data)
        print("test_gradients"); test_gradients(data)
        print("test_g_geometry_and_shadow_physics"); test_g_geometry_and_shadow_physics(data)
        print("test_metrics_and_augment"); test_metrics_and_augment(data)
        print("test_train_and_eval"); test_train_and_eval(data, root)
        if args.vjepa_repo:
            print("test_real_vjepa"); test_real_vjepa(os.path.expanduser(args.vjepa_repo), data)
        print("ALL MELD TESTS PASSED" + ("" if args.vjepa_repo else " (real V-JEPA test skipped: pass --vjepa_repo)"))
    finally:
        shutil.rmtree(root, ignore_errors=True)
