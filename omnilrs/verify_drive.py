#!/usr/bin/env python3
"""
Check that depth, camera poses and intrinsics of converted MELD drives agree with each other.

    python verify_drive.py /path/to/MELD-LunarDrives            # all drives
    python verify_drive.py /path/to/MELD-LunarDrives/<drive>    # one drive

Test: take frame i, lift every pixel to 3D with its depth and pose, project it into frame j, and compare the
predicted depth there with frame j's own depth map. On a static scene with correct labels the median
relative difference is well under 1 %.

The script also tries the usual mistakes (pose one frame early or late, rotation stored transposed, focal
length off) and says which one fits best, so a failed check comes with a diagnosis.
PASS = the data as saved gives a median error below --tol (default 1 %).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import cv2
import numpy as np


def load_depth(path: str) -> np.ndarray:
    return cv2.imread(path, cv2.IMREAD_UNCHANGED).astype(np.float64) / 1000.0


def reproject_error(d_i, d_j, K_i, K_j, T_i, T_j, stride: int = 0):
    """Median relative depth difference for pixels of frame i that land on valid, unoccluded pixels of j."""
    H, W = d_i.shape
    stride = stride or max(1, min(H, W) // 128)
    v, u = np.mgrid[0:H:stride, 0:W:stride]
    z = d_i[v, u]
    ok = z > 0
    u, v, z = u[ok] + 0.5, v[ok] + 0.5, z[ok]
    pc = np.stack([(u - K_i[0, 2]) / K_i[0, 0] * z, (v - K_i[1, 2]) / K_i[1, 1] * z, z], axis=1)
    pw = pc @ T_i[:3, :3].T + T_i[:3, 3]
    Tj_inv = np.linalg.inv(T_j)
    pj = pw @ Tj_inv[:3, :3].T + Tj_inv[:3, 3]
    front = pj[:, 2] > 0.05
    uj = K_j[0, 0] * pj[:, 0] / np.where(front, pj[:, 2], 1) + K_j[0, 2]
    vj = K_j[1, 1] * pj[:, 1] / np.where(front, pj[:, 2], 1) + K_j[1, 2]
    inside = front & (uj >= 0.5) & (uj < W - 0.5) & (vj >= 0.5) & (vj < H - 0.5)
    if inside.sum() < 200:
        return np.nan, int(inside.sum())
    zt = d_j[np.floor(vj[inside]).astype(int), np.floor(uj[inside]).astype(int)]
    zp = pj[inside, 2]
    good = zt > 0
    if good.sum() < 200:
        return np.nan, int(good.sum())
    rel = np.abs(zp[good] - zt[good]) / zt[good]
    # occluded points (something nearer in frame j) are not label errors: use the better 80 %
    rel = np.sort(rel)[: int(0.8 * len(rel))]
    return float(np.median(rel)), int(good.sum())


def check_drive(ddir: str, tol: float, max_pairs: int = 12) -> dict:
    T = np.load(os.path.join(ddir, "poses.npy"))
    Fz = np.load(os.path.join(ddir, "frames.npz"))
    Ks, leg, valid = Fz["K"], Fz["leg"], Fz["valid_frame"]
    files = sorted(glob.glob(os.path.join(ddir, "depth", "*.png")))
    n = len(files)
    assert n == len(T), f"{ddir}: {n} depth files but {len(T)} poses"
    # pairs inside one leg, a few frames apart, with real camera motion
    pairs = []
    for i in np.linspace(0, n - 1, max_pairs * 4).astype(int):
        for gap in (3, 8):
            j = i + gap
            if j < n and leg[i] == leg[j] and valid[i] and valid[j] \
                    and 0.03 < np.linalg.norm(T[i, :3, 3] - T[j, :3, 3]) < 3.0 and 4 <= i and j + 1 < n:
                pairs.append((int(i), int(j)))
    pairs = pairs[:: max(1, len(pairs) // max_pairs)][:max_pairs]
    if not pairs:
        return dict(drive=os.path.basename(ddir), status="SKIP (no moving frame pairs)")
    cache = {}
    D = lambda k: cache.setdefault(k, load_depth(files[k]))
    flipR = lambda M: np.block([[M[:3, :3].T, M[:3, 3:4]], [np.zeros((1, 3)), np.ones((1, 1))]])
    hyps = {
        "as_saved": lambda i, j: (Ks[i], Ks[j], T[i], T[j]),
        "pose_one_frame_late": lambda i, j: (Ks[i], Ks[j], T[i + 1], T[j + 1]),
        "pose_one_frame_early": lambda i, j: (Ks[i], Ks[j], T[i - 1], T[j - 1]),
        "rotation_transposed": lambda i, j: (Ks[i], Ks[j], flipR(T[i]), flipR(T[j])),
    }
    for k in (2, 3, 4):                     # renderer delay of k records: image i shows camera i - k
        hyps[f"image_{k}_records_late"] = (lambda i, j, k=k: (Ks[i], Ks[j], T[i - k], T[j - k]))
    for s in (0.9, 1.1):
        def scaled(i, j, s=s):
            Ki, Kj = Ks[i].copy(), Ks[j].copy()
            Ki[0, 0] *= s; Ki[1, 1] *= s; Kj[0, 0] *= s; Kj[1, 1] *= s
            return Ki, Kj, T[i], T[j]
        hyps[f"focal_x{s}"] = scaled
    res = {}
    for name, fn in hyps.items():
        errs = []
        for i, j in pairs:
            Ki, Kj, Ti, Tj = fn(i, j)
            e, _ = reproject_error(D(i), D(j), Ki, Kj, Ti, Tj)
            errs.append(e)
        res[name] = float(np.nanmedian(errs)) if np.isfinite(errs).any() else np.nan
    best = min((k for k in res if np.isfinite(res[k])), key=lambda k: res[k], default="as_saved")
    ok = np.isfinite(res["as_saved"]) and res["as_saved"] < tol
    # two legs of one drive must agree as well (same world, the sun moved but the ground did not)
    cross = np.nan
    if len(np.unique(leg)) > 1:
        a, b = np.where((leg == 0) & valid)[0], np.where((leg == 1) & valid)[0]
        cand = a[:: max(1, len(a) // 10)]
        errs = []
        for j in b[:: max(1, len(b) // 6)]:
            # the first-pass frame that sees most of the same ground (works for out-and-back too)
            scored = [reproject_error(D(int(i)), D(int(j)), Ks[i], Ks[j], T[i], T[j]) for i in cand]
            scored = [(cnt, e) for e, cnt in scored if np.isfinite(e)]
            if scored:
                errs.append(max(scored)[1])
        if errs:
            cross = float(np.nanmedian(errs))
    return dict(drive=os.path.basename(ddir), status="PASS" if ok else "FAIL", median_rel_err=res["as_saved"],
                best_hypothesis=best, all=res, cross_leg_err=cross, pairs=len(pairs))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--max_drives", type=int, default=0)
    args = ap.parse_args()
    drives = [args.path] if os.path.exists(os.path.join(args.path, "poses.npy")) else \
        sorted(os.path.dirname(p) for p in glob.glob(os.path.join(args.path, "*", "poses.npy")))
    if args.max_drives:
        drives = drives[: args.max_drives]
    if not drives:
        sys.exit("no drives found")
    n_fail = 0
    for d in drives:
        r = check_drive(d, args.tol)
        if r["status"].startswith("SKIP"):
            print(f"{r['drive']}: {r['status']}")
            continue
        line = f"{r['drive']}: {r['status']}  median error {r['median_rel_err']:.4f} over {r['pairs']} pairs"
        if np.isfinite(r["cross_leg_err"]):
            line += f", between passes {r['cross_leg_err']:.4f}"
        print(line)
        if r["status"] == "FAIL":
            n_fail += 1
            print("   errors by hypothesis:", json.dumps({k: round(v, 4) for k, v in r["all"].items()}))
            if r["best_hypothesis"] != "as_saved":
                print(f"   best fit: {r['best_hypothesis']}  -> the labels are probably wrong in exactly this way")
                if r["best_hypothesis"].startswith("image_") or r["best_hypothesis"] == "pose_one_frame_early":
                    k = 1 if r["best_hypothesis"] == "pose_one_frame_early" else int(r["best_hypothesis"].split("_")[1])
                    print(f"   the renderer delivers images {k} record(s) late: convert again with --lag {k}")
    print(f"\n{len(drives) - n_fail} of {len(drives)} drives passed")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
