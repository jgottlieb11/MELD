#!/usr/bin/env python3
"""
REAL MOON TEST: single-image depth on Chang'e-3 (real lunar images with depth, 168 images).

There are no earlier frames, so memory is empty: this measures how well each trained model (Base,
Base-continued, K, G) transfers from the simulator to real images. It does NOT test memory.

Scoring is the same as the team paper's Table 5: per-image MEDIAN SCALING (pred * median(gt)/median(pred)
on valid pixels), then AbsRel; the reported number is the mean over images. Median scaling is needed because
metric scale does not transfer to an unknown camera. For the same reason the focal length given to the
model does not matter here: it only shifts the whole log-depth map, which median scaling removes.

Folder layout (as in Drive Milestone_1/VJEPA21_Real_Baseline/datasets/Change3):
    images/NNN.png   depth/NNN.npy   masks/NNN.npy (optional; >0 = valid)
Any other layout (POLAR, Shoemaker, ...): photo/depth(/mask) files are paired automatically by matching
file names after removing folder/name words like depth, gt, image, rgb, mask (see find_pairs). Use
--list_only to see how many pairs are found before running a model. Depth units do not matter (median scaling).

  python eval_real.py --root .../Change3 --ckpt RUNS/K/last.pt --out RUNS/K/real_change3.json --vjepa_repo ... --vjepa_ckpt ... --encoder vitb
"""
from __future__ import annotations

import argparse
import glob
import json
import os
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from meld.model import build_model

FOV_DEG = 60.0     # any value gives the same median-scaled result (see above); fixed, not tuned


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--vjepa_repo", default="~/vjepa2")
    ap.add_argument("--vjepa_ckpt", default="~/vjepa2_1_vitl_dist_vitG_384.pt")
    ap.add_argument("--encoder", default=None)
    ap.add_argument("--size", type=int, default=384)
    ap.add_argument("--max_images", type=int, default=0, help="test only")
    ap.add_argument("--name", default="Chang'e-3", help="dataset name for the printed label")
    ap.add_argument("--max_depth", type=float, default=0, help="depth >= this (file units) = invalid, e.g. far clip")
    ap.add_argument("--list_only", action="store_true", help="only count photo/depth pairs, no model")
    return ap.parse_args(argv)


def square(a, size, interp):
    H, W = a.shape[:2]
    s = min(H, W)
    y0, x0 = (H - s) // 2, (W - s) // 2
    return cv2.resize(np.ascontiguousarray(a[y0:y0 + s, x0:x0 + s]), (size, size), interpolation=interp)


IMG_EXT = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")
ARR_EXT = (".npy", ".npz", ".exr", ".pfm")
WORDS = ("groundtruth", "depths", "depth", "gt", "images", "image", "imgs", "img", "rgb", "masks", "mask", "valid", "color")


def _key(rel):
    """Pairing key: path and file name with the 'kind' words (depth/gt/image/rgb/mask...) removed."""
    import re
    parts = rel.replace(os.sep, "/").split("/")
    dirs = [d for d in parts[:-1] if not any(w in d.lower() for w in WORDS)]
    stem = os.path.splitext(parts[-1])[0].lower()
    for w in WORDS:
        stem = re.sub(rf"(^|[_\-.]){w}(?=$|[_\-.])", r"\1", stem)
    stem = re.sub(r"[_\-.]+", "_", stem).strip("_")
    return "/".join(dirs + [stem])


def _kind(rel):
    """image / depth / mask, judged from the nearest name that says so (file name first, then folders)."""
    import re
    parts = rel.replace(os.sep, "/").lower().split("/")
    ext = os.path.splitext(parts[-1])[1]
    if ext not in IMG_EXT + ARR_EXT:
        return None
    levels = [os.path.splitext(parts[-1])[0]] + parts[-2::-1]
    for lv in levels:
        t = set(re.split(r"[_\-.\s]+", lv))
        if t & {"mask", "masks", "valid"}:
            return "mask"
        if "disparity" in lv or "disp" in t:
            return None
        if t & {"depth", "depths", "gt", "groundtruth"} or "depth" in lv:
            return "depth"
        if t & {"image", "images", "img", "imgs", "rgb", "color", "left", "caml"}:
            return "image"
    return "image" if ext in IMG_EXT else "depth"


def find_pairs(root):
    """List of (name, image_path, depth_path, mask_path_or_None)."""
    if os.path.isdir(os.path.join(root, "depth")) and os.path.isdir(os.path.join(root, "images")):   # Chang'e-3 layout
        def first(folder, n, exts):
            for e in exts:
                q = os.path.join(root, folder, n + e)
                if os.path.isfile(q):
                    return q
            return None
        out = []
        for p in sorted(glob.glob(os.path.join(root, "depth", "*"))):
            n, e = os.path.splitext(os.path.basename(p))
            if e.lower() not in ARR_EXT + IMG_EXT or n.startswith("."):
                continue
            ip, mp = first("images", n, IMG_EXT), first("masks", n, ARR_EXT + IMG_EXT)
            if ip:
                out.append((n, ip, p, mp))
        return out
    found = {"image": {}, "depth": {}, "mask": {}}
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.startswith(".") or f.endswith((".metadata", ".lock")):
                continue
            rel = os.path.relpath(os.path.join(dp, f), root)
            k = _kind(rel)
            if k:
                found[k].setdefault(_key(rel), os.path.join(dp, f))
    out = []
    for key in sorted(found["depth"]):
        if key in found["image"]:
            out.append((key, found["image"][key], found["depth"][key], found["mask"].get(key)))
    return out


def read_array(path):
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        a = np.load(path)
    elif ext == ".npz":
        z = np.load(path)
        a = z["depth"] if "depth" in z.files else z[z.files[0]]
    elif ext == ".pfm":
        with open(path, "rb") as fh:
            ch = 3 if fh.readline().strip() == b"PF" else 1
            w, h = map(int, fh.readline().split())
            sc = float(fh.readline())
            a = np.fromfile(fh, "<f4" if sc < 0 else ">f4").reshape(h, w, ch)[::-1, :, 0]
    else:
        os.environ.setdefault("OPENCV_IO_ENABLE_OPENEXR", "1")
        a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        assert a is not None, f"cannot read {path}"
        if a.ndim == 3:
            a = a[..., 0]
    return np.asarray(a, dtype=np.float32).squeeze()


def load(pair, size, max_depth=0.0):
    _, ipath, dpath, mpath = pair
    img = cv2.imread(ipath, cv2.IMREAD_UNCHANGED)
    if img.dtype != np.uint8:                                              # 16-bit: scale to [0,1] by its own max range
        img = (img.astype(np.float32) / (65535.0 if img.max() > 4095 else 4095.0) * 255.0).clip(0, 255).astype(np.uint8)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else cv2.cvtColor(img[..., :3], cv2.COLOR_BGR2RGB)
    depth = read_array(dpath)
    mask = read_array(mpath) > 0 if mpath else np.ones_like(depth, dtype=bool)
    shapes = dict(image=img.shape[:2], depth=depth.shape, mask=mask.shape)
    if depth.shape != img.shape[:2]:                                       # bring labels onto the image grid
        depth = cv2.resize(depth, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = cv2.resize(mask.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    img = square(img, size, cv2.INTER_AREA).astype(np.float32) / 255.0
    depth = square(depth, size, cv2.INTER_NEAREST)
    mask = square(mask.astype(np.uint8), size, cv2.INTER_NEAREST) > 0
    valid = mask & np.isfinite(depth) & (depth > 0)
    if max_depth > 0:
        valid &= depth < max_depth
    return img, np.where(valid, depth, 0.0).astype(np.float32), shapes


def main(argv=None):
    args = get_args(argv)
    pairs = find_pairs(args.root)
    if args.list_only:
        print(f"{args.name}: {len(pairs)} photo/depth pairs" + (f", e.g. {pairs[0][1:]}" if pairs else ""))
        return len(pairs)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    targs = SimpleNamespace(**{**ck["args"], "vjepa_repo": args.vjepa_repo, "vjepa_ckpt": args.vjepa_ckpt})
    if args.encoder is not None and not ck["args"].get("dummy_backbone"):
        assert ck["args"].get("encoder", "vitl") == args.encoder, "checkpoint encoder does not match --encoder"
    torch.manual_seed(int(ck["args"].get("seed", 0)))
    model = build_model(targs, device)
    model.load_trainable(ck["model"])
    model.eval()
    status = "FINAL" if ck.get("complete") else f"INCOMPLETE: stopped at epoch {(ck.get('epoch') or 0) + 1} of {ck.get('epochs')}"
    print("checkpoint:", status, "| variant", model.variant, "|", len(pairs), "pairs", flush=True)

    names = pairs[: args.max_images] if args.max_images else pairs
    assert names, f"no image/depth pairs under {args.root}"
    f = 0.5 * args.size / np.tan(np.radians(FOV_DEG) / 2)
    K = torch.tensor([[f, 0, args.size / 2], [0, f, args.size / 2], [0, 0, 1]], dtype=torch.float32, device=device)
    rows, pooled_err, pooled_n, ratio = [], 0.0, 0, []
    with torch.no_grad():
        for i, n in enumerate(names):
            if i and i % 200 == 0:
                print(f"  {i} of {len(names)} images done", flush=True)
            img, gt, shapes = load(n, args.size, args.max_depth)
            if i == 0:
                vv = gt[gt > 0]
                print("first file shapes (image, depth, mask):", shapes, "| valid depth min/median/max:",
                      (round(float(vv.min()), 3), round(float(np.median(vv)), 3), round(float(vv.max()), 3)) if vv.size else "none")
            g = torch.from_numpy(gt).to(device)
            v = g > 0
            if int(v.sum()) < 50:
                continue
            x = torch.from_numpy(img).permute(2, 0, 1)[None, None].to(device)            # [1,1,3,H,W]
            T = torch.eye(4, device=device)[None, None]
            pred = torch.exp(model(x, K[None, None], T)["log_depth"][0, 0, 0]).double()
            p, gg = pred[v], g[v].double()
            s = gg.median() / p.median()
            ratio.append(float(1 / s))
            e = ((p * s - gg).abs() / gg)
            rows.append(dict(name=n[0], absrel=float(e.mean()), pixels=int(v.sum())))
            pooled_err += float(e.sum()); pooled_n += int(v.sum())
    res = dict(label=f"REAL ({args.name}), single image, memory empty, median-scaled AbsRel", ckpt=args.ckpt, status=status,
               variant=model.variant, step=ck.get("step"), n_images=len(rows),
               absrel_median_scaled=float(np.mean([r["absrel"] for r in rows])),
               absrel_median_scaled_pooled=pooled_err / max(pooled_n, 1),
               median_pred_over_gt=float(np.median(ratio)), per_image=rows)
    json.dump(res, open(args.out, "w"), indent=1)
    print(f"{res['label']} | {status} | {len(rows)} images | AbsRel {res['absrel_median_scaled']:.4f} "
          f"(pixel-pooled {res['absrel_median_scaled_pooled']:.4f})")


if __name__ == "__main__":
    main()
