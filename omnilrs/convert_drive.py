#!/usr/bin/env python3
"""
Convert one raw MELD drive session (written by meld_drive.py inside OmniLRS) into the MELD dataset format.

    python convert_drive.py data_meld/<session_hash> --out /path/to/MELD-LunarDrives [--delete_raw]

Output, one folder per drive:
    s<seed>_w<world>_d<drive>/
        rgb/000000.png       8-bit RGB as rendered
        depth/000000.png     uint16 planar depth in millimetres, 0 = no surface (sky / beyond the map)
        shadow/000000.png    uint8 flags: bit 1 = geometric shadow (terrain or rock blocks the sun),
                                          bit 2 = very dark pixel. 0 = lit. Use (mask > 0) as "shadow".
        poses.npy            [n,4,4] camera-to-world, OpenCV camera axes (+X right, +Y down, +Z forward)
        frames.npz           per frame: leg, to_sun, sun_elev_deg, sun_az_deg, hours, valid_frame
        meta.json            K, image size, drive kind, shadow / brightness statistics

How the shadow mask is made (no extra rendering needed):
  1. Occluder height map = the simulator's terrain height map, raised wherever any frame of this world saw
     a higher surface (rocks). 2.5 cm grid.
  2. For a sun direction, the "shadow ceiling" Z(x, y) is the height below which a point is hidden from the
     sun by something between it and the sun. Along the sun direction this is an exact running maximum.
  3. A pixel is in geometric shadow when its 3D point (from exact depth and pose) lies below that ceiling.
Rocks that no frame ever saw are missing from step 1, so very dark pixels are flagged separately (bit 2).
The agreement between the two flags is printed: low agreement means the sun direction or poses are wrong.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import shutil
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

USD_TO_OPENCV = np.diag([1.0, -1.0, -1.0])
MAX_DEPTH_M = 65.0


# ------------------------------------------------------------------------------------------ raw session
def list_indexed(folder: str, ext: str) -> Dict[int, str]:
    """OmniLRS writers save <root>/<k>/<i>.<ext> with <i> restarting in every numbered sub-folder."""
    out = {}
    subs = sorted((d for d in os.listdir(folder) if d.isdigit()), key=int)
    sizes = [len(glob.glob(os.path.join(folder, d, "*." + ext))) for d in subs]
    per_folder = max(sizes) if sizes else 0
    for d in subs:
        for p in glob.glob(os.path.join(folder, d, "*." + ext)):
            out[int(d) * per_folder + int(os.path.splitext(os.path.basename(p))[0])] = p
    return out


def read_rgb(path: str) -> np.ndarray:
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None:
        raise IOError(f"cannot read {path}")
    if a.ndim == 2:
        return np.repeat(a[:, :, None], 3, axis=2)
    return cv2.cvtColor(a[:, :, :3], cv2.COLOR_BGR2RGB)


def read_depth_m(path: str) -> np.ndarray:
    d = np.load(path)["depth"].astype(np.float32)
    d[~np.isfinite(d)] = 0.0
    d[(d <= 0) | (d > MAX_DEPTH_M)] = 0.0
    return d


# --------------------------------------------------------------------------------------------- geometry
def unproject(depth: np.ndarray, K: np.ndarray, T_wc_cv: np.ndarray) -> np.ndarray:
    """World points [H,W,3] from planar depth (pixel centres at +0.5)."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    pc = np.stack([x, y, depth], axis=-1)
    return pc @ T_wc_cv[:3, :3].T + T_wc_cv[:3, 3]


def bilinear(grid: np.ndarray, gx: np.ndarray, gy: np.ndarray, fill: float) -> np.ndarray:
    """Sample grid[yi, xi] at fractional (gx, gy); `fill` outside."""
    H, W = grid.shape
    x0, y0 = np.floor(gx).astype(np.int64), np.floor(gy).astype(np.int64)
    tx, ty = gx - x0, gy - y0
    ok = (x0 >= 0) & (y0 >= 0) & (x0 < W - 1) & (y0 < H - 1)
    x0c, y0c = np.clip(x0, 0, W - 2), np.clip(y0, 0, H - 2)
    val = ((1 - tx) * (1 - ty) * grid[y0c, x0c] + tx * (1 - ty) * grid[y0c, x0c + 1]
           + (1 - tx) * ty * grid[y0c + 1, x0c] + tx * ty * grid[y0c + 1, x0c + 1])
    return np.where(ok, val, fill)


class ShadowCeiling:
    """
    Shadow ceiling for one height map and one sun direction.
    Work in a frame rotated so the sun lies along +a. Then for each row of constant b:
        ceiling(a_i) = max over j > i of [ H(a_j) - (a_j - a_i) * tan(elev) ]
    which is a reverse running maximum of H(a_j) - a_j*tan(elev), plus a_i*tan(elev).
    """

    def __init__(self, heightmap: np.ndarray, res: float, to_sun: np.ndarray, origin=(0.0, 0.0)):
        self.res, self.origin = float(res), np.asarray(origin, dtype=np.float64)
        d = np.asarray(to_sun[:2], dtype=np.float64)
        n = np.linalg.norm(d)
        self.elev_tan = float(to_sun[2] / max(n, 1e-9))
        self.d = d / max(n, 1e-9)                       # horizontal unit vector toward the sun
        self.p = np.array([-self.d[1], self.d[0]])      # perpendicular
        Hm, Wm = heightmap.shape
        corners = np.array([[0, 0], [Wm - 1, 0], [0, Hm - 1], [Wm - 1, Hm - 1]], dtype=np.float64) * res + self.origin
        a, b = corners @ self.d, corners @ self.p
        self.a0, self.b0 = a.min(), b.min()
        na, nb = int(math.ceil((a.max() - self.a0) / res)) + 1, int(math.ceil((b.max() - self.b0) / res)) + 1
        A, B = np.meshgrid(self.a0 + np.arange(na) * res, self.b0 + np.arange(nb) * res)   # [nb, na]
        X, Y = A * self.d[0] + B * self.p[0], A * self.d[1] + B * self.p[1]
        low = float(np.nanmin(heightmap)) - 1e3
        Hr = bilinear(heightmap, (X - self.origin[0]) / res, (Y - self.origin[1]) / res, fill=low)
        slope = np.arange(na) * res * self.elev_tan
        G = Hr - slope[None, :]
        run = np.maximum.accumulate(G[:, ::-1], axis=1)[:, ::-1]          # max over j >= i
        run = np.concatenate([run[:, 1:], np.full((nb, 1), low)], axis=1)  # max over j > i
        self.ceiling = run + slope[None, :]
        self.low = low

    def shadowed(self, pts: np.ndarray, eps: float = 0.015) -> np.ndarray:
        """True where world points [...,3] lie below the shadow ceiling."""
        a = pts[..., 0] * self.d[0] + pts[..., 1] * self.d[1]
        b = pts[..., 0] * self.p[0] + pts[..., 1] * self.p[1]
        z = bilinear(self.ceiling, (a - self.a0) / self.res, (b - self.b0) / self.res, fill=self.low)
        return pts[..., 2] < z - eps


def align_heightmap(heightmap: np.ndarray, res: float, pts: np.ndarray) -> Tuple[Optional[np.ndarray], float, str]:
    """
    The simulator's height map should satisfy H[y/res, x/res] = terrain z. Check it against observed points
    (rocks make points higher, so compare with a low percentile). Tries flips/transposes if the direct one fails.
    """
    best = (None, np.inf, "none")
    options = {"as_saved": heightmap, "flip_y": heightmap[::-1], "flip_x": heightmap[:, ::-1],
               "transpose": heightmap.T, "flip_xy": heightmap[::-1, ::-1]}
    for name, H in options.items():
        z = bilinear(np.ascontiguousarray(H), pts[:, 0] / res, pts[:, 1] / res, fill=np.nan)
        r = pts[:, 2] - z
        r = r[np.isfinite(r)]
        if r.size < 100:
            continue
        err = float(np.median(np.abs(r - np.percentile(r, 20))) + abs(np.percentile(r, 20)))
        if err < best[1]:
            best = (np.ascontiguousarray(H), err, name)
        if name == "as_saved" and err < 0.03:
            break
    return best


def luminance(rgb: np.ndarray) -> np.ndarray:
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) / 255.0


# ----------------------------------------------------------------------------------------------- convert
def convert_session(session: str, out_root: str, dark_thresh: float = 0.03, delete_raw: bool = False,
                    verbose: bool = True, lag: int = 0) -> list:
    """lag: the image/depth saved at record i shows the camera of record i - lag (renderer delay).
    Measure it with verify_drive.py, which tests lags 1-4. Records whose image is missing are dropped."""
    meta = json.load(open(os.path.join(session, "meld_session.json")))
    F = dict(np.load(os.path.join(session, "meld_frames.npz")))
    n = len(F["world_index"])
    cam_dirs = [d for d in os.listdir(session) if d.endswith("_rgb")]
    assert len(cam_dirs) == 1, f"expected one *_rgb folder in {session}, found {cam_dirs}"
    prefix = cam_dirs[0][: -len("_rgb")]
    rgb_files = list_indexed(os.path.join(session, prefix + "_rgb"), "png")
    dep_files = list_indexed(os.path.join(session, prefix + "_depth"), "npz")
    if not (len(rgb_files) >= n and len(dep_files) >= n):
        raise RuntimeError(f"{session}: {n} frame records but {len(rgb_files)} rgb / {len(dep_files)} depth files")
    if len(rgb_files) != n and verbose:
        print(f"  note: {len(rgb_files)} images for {n} records (an interrupted run); extra images are ignored")
    if lag:
        rgb_files = {i: rgb_files[i + lag] for i in range(n - lag)}
        dep_files = {i: dep_files[i + lag] for i in range(n - lag)}
        F = {k: v[: n - lag] for k, v in F.items()}
        n -= lag
        if verbose:
            print(f"  lag {lag}: image of record i+{lag} paired with the camera of record i; last {lag} records dropped")
    res = float(meta["terrain_resolution_m"])
    T_cv = F["T_wc_usd"].copy()
    T_cv[:, :3, :3] = T_cv[:, :3, :3] @ USD_TO_OPENCV
    seed = int(meta["env_seed"])
    done = []

    for w in np.unique(F["world_index"]):
        idx_w = np.where(F["world_index"] == w)[0]
        hm_path = os.path.join(session, f"world_{int(w):04d}_heightmap.npy")
        heightmap = np.load(hm_path).astype(np.float64) if os.path.exists(hm_path) else None
        if heightmap is not None:              # keep the terrain (without rocks) for terrain-type masks later
            os.makedirs(os.path.join(out_root, "_heightmaps"), exist_ok=True)
            np.save(os.path.join(out_root, "_heightmaps", f"s{seed:06d}_w{int(w):04d}.npy"), heightmap.astype(np.float32))

        # ---- pass 1: fuse every frame's points into an occluder height map (mean height per cell)
        def fuse(shape):
            acc, cnt = np.zeros(shape), np.zeros(shape)
            for i in idx_w:
                d = read_depth_m(dep_files[int(i)])
                P = unproject(d, F["K"][i], T_cv[i])[::2, ::2][d[::2, ::2] > 0]
                xi, yi = np.rint(P[:, 0] / res).astype(np.int64), np.rint(P[:, 1] / res).astype(np.int64)
                ok = (xi >= 0) & (yi >= 0) & (xi < shape[1]) & (yi < shape[0])
                np.add.at(acc, (yi[ok], xi[ok]), P[ok, 2])
                np.add.at(cnt, (yi[ok], xi[ok]), 1.0)
            return np.where(cnt > 0, acc / np.maximum(cnt, 1), -np.inf)

        pts_sample = []
        for i in idx_w[:: max(1, len(idx_w) // 40)]:
            d = read_depth_m(dep_files[int(i)])
            P = unproject(d, F["K"][i], T_cv[i])[::4, ::4][d[::4, ::4] > 0]
            pts_sample.append(P)
        pts_cat = np.concatenate(pts_sample) if pts_sample else np.zeros((0, 3))
        align_name, align_err = "no_heightmap", float("nan")
        if heightmap is not None:
            H_al, align_err, align_name = align_heightmap(heightmap, res, pts_cat)
            if H_al is None or align_err > 0.08:
                if verbose:
                    print(f"  WARNING world {w}: simulator height map does not match the depth "
                          f"(error {align_err:.3f} m); using observed points only")
                fused = fuse(heightmap.shape)
                occ = np.where(np.isfinite(fused), fused, np.nanmin(pts_cat[:, 2]) - 5.0)
                align_name = "rejected"
            else:
                occ = np.maximum(H_al, fuse(H_al.shape))
            origin = (0.0, 0.0)
        else:
            lo = np.floor(pts_cat[:, :2].min(0) - 1.0)
            size = np.ceil((pts_cat[:, :2].max(0) + 1.0 - lo) / res).astype(int)
            occ = np.full((size[1], size[0]), pts_cat[:, 2].min() - 5.0)
            xi = np.rint((pts_cat[:, 0] - lo[0]) / res).astype(int)
            yi = np.rint((pts_cat[:, 1] - lo[1]) / res).astype(int)
            np.maximum.at(occ, (yi, xi), pts_cat[:, 2])
            origin = tuple(lo)

        # ---- pass 2: write each drive
        for dr in np.unique(F["drive_index"][idx_w]):
            idx = idx_w[F["drive_index"][idx_w] == dr]
            idx = idx[np.argsort(F["frame_in_drive"][idx])]
            name = f"s{seed:06d}_w{int(w):04d}_d{int(dr):02d}"
            ddir = os.path.join(out_root, name)
            for sub in ("rgb", "depth", "shadow"):
                os.makedirs(os.path.join(ddir, sub), exist_ok=True)
            ceilings: Dict[int, ShadowCeiling] = {}
            stats = dict(valid_frac=[], shadow_frac=[], dark_frac=[], sat_frac=[], lum_median=[],
                         agree_dark_in_geo=[], near_p01=[])
            valid_frame = np.ones(len(idx), dtype=bool)
            lit_frac = np.zeros(len(idx), dtype=np.float32)       # share of ground pixels that are lit and not dark
            for k, i in enumerate(idx):
                rgb, d = read_rgb(rgb_files[int(i)]), read_depth_m(dep_files[int(i)])
                leg = int(F["leg_index"][i])
                if leg not in ceilings:
                    ceilings[leg] = ShadowCeiling(occ, res, F["to_sun"][i], origin)
                valid = d > 0
                P = unproject(d, F["K"][i], T_cv[i])
                geo = ceilings[leg].shadowed(P) & valid
                lum = luminance(rgb)
                dark = (lum < dark_thresh) & valid
                mask = (geo.astype(np.uint8) * 1) | (dark.astype(np.uint8) * 2)
                cv2.imwrite(os.path.join(ddir, "rgb", f"{k:06d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(os.path.join(ddir, "depth", f"{k:06d}.png"),
                            np.clip(np.rint(d * 1000.0), 0, 65535).astype(np.uint16))
                cv2.imwrite(os.path.join(ddir, "shadow", f"{k:06d}.png"), mask)
                nv = max(int(valid.sum()), 1)
                near = float(np.percentile(d[valid], 1)) if valid.any() else 0.0
                stats["valid_frac"].append(valid.mean()); stats["shadow_frac"].append((mask > 0).sum() / nv)
                stats["dark_frac"].append(dark.sum() / nv); stats["sat_frac"].append(((lum > 0.98) & valid).sum() / nv)
                stats["lum_median"].append(float(np.median(lum[valid])) if valid.any() else 0.0)
                stats["agree_dark_in_geo"].append((dark & geo).sum() / max(int(dark.sum()), 1) if dark.sum() > 50 else np.nan)
                stats["near_p01"].append(near)
                lit_frac[k] = float(((mask == 0) & valid).sum() / nv)
                # a frame is unusable when the camera is inside / touching a rock or sees almost no ground
                valid_frame[k] = (near > 0.15) and (valid.mean() > 0.25)
            np.save(os.path.join(ddir, "poses.npy"), T_cv[idx])
            np.savez_compressed(
                os.path.join(ddir, "frames.npz"), leg=F["leg_index"][idx], to_sun=F["to_sun"][idx],
                sun_elev_deg=F["sun_elev_deg"][idx], sun_az_deg=F["sun_az_deg"][idx],
                hours=F["hours_since_first_leg"][idx], valid_frame=valid_frame, lit_frac=lit_frac, K=F["K"][idx])
            plan = next((p for p in meta.get("drives", [])
                         if int(p["world_index"]) == int(w) and int(p["drive_index"]) == int(dr)), {})
            summary = {k: float(np.nanmean(v)) for k, v in stats.items()}
            json.dump(dict(
                name=name, n_frames=int(len(idx)), width=int(meta["width"]), height=int(meta["height"]),
                K=F["K"][idx[0]].tolist(), env_seed=seed, world_index=int(w), drive_index=int(dr),
                world_id=f"s{seed:06d}_w{int(w):04d}", plan=plan, stats=summary, lag=int(lag),
                heightmap=f"_heightmaps/s{seed:06d}_w{int(w):04d}.npy (terrain without rocks; z at x=j*res, y=i*res)",
                terrain_resolution_m=res,
                heightmap_alignment=align_name, heightmap_alignment_error_m=align_err,
                n_bad_frames=int((~valid_frame).sum()),
                depth_png="uint16 millimetres, 0 = invalid", pose="camera-to-world, OpenCV axes",
                shadow_png="bit 1 geometric shadow, bit 2 very dark pixel; shadow = mask > 0",
                source="OmniLRS (Isaac Sim) MELD drive mode"), open(os.path.join(ddir, "meta.json"), "w"), indent=1)
            done.append(ddir)
            if verbose:
                print(f"  {name}: {len(idx)} frames, shadow {summary['shadow_frac']:.0%}, median brightness "
                      f"{summary['lum_median']:.2f}, saturated {summary['sat_frac']:.1%}, dark pixels inside "
                      f"geometric shadow {summary['agree_dark_in_geo']:.0%}, bad frames {(~valid_frame).sum()}")
    if delete_raw:
        shutil.rmtree(session)
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("session", help="folder that contains meld_frames.npz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dark_thresh", type=float, default=0.03, help="sRGB luminance below this = very dark")
    ap.add_argument("--delete_raw", action="store_true")
    ap.add_argument("--lag", type=int, default=0, help="renderer delay in records (see verify_drive.py)")
    args = ap.parse_args()
    done = convert_session(args.session, args.out, args.dark_thresh, args.delete_raw, lag=args.lag)
    print(f"converted {len(done)} drives into {args.out}")


if __name__ == "__main__":
    main()
