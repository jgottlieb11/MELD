"""
End-to-end test of the OmniLRS-side tools WITHOUT Isaac Sim.

A small numpy ray-marcher stands in for the simulator: it renders depth and shaded images of a height-field
world from the exact camera poses the drive planner produces, and writes them in the raw layout that
OmniLRS + meld_drive.py write. Then the real converter and verifier run on it.

Checks:
  1. plans: paths stay inside the map, never face the edge from close up, sun moves at 0.508 deg/h
  2. camera matrices are valid rotations and look where they should
  3. convert_drive.py: depth/pose round trip, shadow mask against ray-marched ground truth
  4. verify_drive.py: passes on correct data, fails (with the right diagnosis) on shifted poses
"""
import json
import math
import os
import shutil
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "omnilrs"))
import convert_drive as cd  # noqa: E402
import meld_drive_plan as mdp  # noqa: E402
import verify_drive as vd  # noqa: E402

RES = 0.05
W = H = 96


def make_world(rng, size=20.0):
    n = int(size / RES) + 1
    y, x = np.mgrid[0:n, 0:n] * RES
    terrain = 0.25 * np.sin(x / 2.3) * np.cos(y / 3.1) + 0.1 * np.sin(x / 0.9 + y / 1.3)
    rocks = np.zeros_like(terrain)
    for _ in range(60):
        cx, cy, r, h = rng.uniform(2, 18), rng.uniform(2, 18), rng.uniform(0.15, 0.5), rng.uniform(0.2, 0.7)
        rocks = np.maximum(rocks, h * np.clip(1 - ((x - cx) ** 2 + (y - cy) ** 2) / r ** 2, 0, 1) ** 0.5)
    return terrain, terrain + rocks


def render(true_h, T_wc_usd, K, to_sun):
    """Depth (planar), true shadow and a shaded image by marching rays over the height field."""
    R = T_wc_usd[:3, :3] @ mdp.USD_TO_OPENCV
    o = T_wc_usd[:3, 3]
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    dirs_c = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    dirs_w = dirs_c @ R.T                                   # per unit of planar depth
    depth = np.zeros(len(dirs_w))
    alive = np.ones(len(dirs_w), bool)
    lo = np.zeros(len(dirs_w))
    for z in np.arange(0.1, 30.0, 0.02):
        p = o + dirs_w[alive] * z
        hgt = cd.bilinear(true_h, p[:, 0] / RES, p[:, 1] / RES, fill=np.nan)
        out = ~np.isfinite(hgt)
        hit = np.isfinite(hgt) & (p[:, 2] < hgt)
        idx = np.where(alive)[0]
        depth[idx[hit]] = z
        lo[idx[hit]] = z - 0.02
        alive[idx[hit | out]] = False
        if not alive.any():
            break
    got = depth > 0
    a, b = lo.copy(), depth.copy()                          # bisection refine
    for _ in range(12):
        m = 0.5 * (a + b)
        p = o + dirs_w * m[:, None]
        below = p[:, 2] < cd.bilinear(true_h, p[:, 0] / RES, p[:, 1] / RES, fill=-1e9)
        b = np.where(below, m, b)
        a = np.where(below, a, m)
    depth = np.where(got, b, 0.0)
    P = o + dirs_w * depth[:, None]
    # true shadow: march from the surface point toward the sun
    shadow = np.zeros(len(P), bool)
    hor = to_sun[:2] / np.linalg.norm(to_sun[:2])
    tan_e = to_sun[2] / np.linalg.norm(to_sun[:2])
    for s in np.arange(RES, 30.0, RES / 2):
        q = P[:, :2] + hor * s
        hgt = cd.bilinear(true_h, q[:, 0] / RES, q[:, 1] / RES, fill=-1e9)
        shadow |= (P[:, 2] + 0.02 + s * tan_e) < hgt
    gy, gx = np.gradient(true_h, RES)
    nx = -cd.bilinear(gx, P[:, 0] / RES, P[:, 1] / RES, 0.0)
    ny = -cd.bilinear(gy, P[:, 0] / RES, P[:, 1] / RES, 0.0)
    nrm = np.stack([nx, ny, np.ones_like(nx)], -1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
    shade = np.clip(nrm @ to_sun, 0, None) / max(to_sun[2], 1e-3) * 0.45
    img = np.where(shadow | ~got, 0.0001, shade)
    img8 = (np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)
    return (depth.reshape(H, W).astype(np.float32), (shadow & got).reshape(H, W),
            np.repeat(img8.reshape(H, W, 1), 3, 2))


def write_raw_session(root, seed=3):
    rng = np.random.default_rng(seed)
    terrain, true_h = make_world(rng)
    cfg = mdp.DriveConfig(frames_per_leg=20, min_frames_per_leg=10, step_min_m=0.20, step_max_m=0.30,
                          stop_probability=0.0, drives_per_world=2, p_single=0.0, p_out_and_back=0.5, p_repeat=0.5,
                          cam_height_m=(1.0, 1.6), sun_elev_bins_deg=((6.0, 9.0), (9.0, 12.0), (12.0, 15.0)))
    sess = os.path.join(root, "raw", "abcdefgh")
    os.makedirs(os.path.join(sess, "cam_rgb", "0")); os.makedirs(os.path.join(sess, "cam_depth", "0"))
    hfn = lambda x, y: float(cd.bilinear(terrain, np.array([x / RES]), np.array([y / RES]), 0.0)[0])
    rows = {k: [] for k in ("world_index", "drive_index", "leg_index", "frame_in_drive", "T_wc_usd", "K", "to_sun",
                            "sun_elev_deg", "sun_az_deg", "sun_intensity", "hours_since_first_leg")}
    truth, g, plans = [], 0, []
    np.save(os.path.join(sess, "world_0000_heightmap.npy"), terrain.astype(np.float32))   # rocks NOT included
    for plan in mdp.plan_world(seed, 0, cfg):
        K = mdp.intrinsics_from_fov(plan.hfov_deg, W, H)
        fid = 0
        for li, leg in enumerate(plan.legs):
            to_sun = mdp.sun_direction(leg.sun_elev_deg, leg.sun_az_deg)
            poses = mdp.leg_camera_poses(leg, plan, cfg, hfn, rng)
            for i in range(len(leg)):
                depth, shadow, img = render(true_h, poses[i], K, to_sun)
                cv2.imwrite(os.path.join(sess, "cam_rgb", "0", f"{g:04d}.png"),
                            cv2.cvtColor(np.dstack([img, np.full((H, W), 255, np.uint8)]), cv2.COLOR_RGBA2BGRA))
                np.savez_compressed(os.path.join(sess, "cam_depth", "0", f"{g:04d}.npz"), depth=depth)
                truth.append(shadow)
                for k, val in zip(rows, (0, plan.drive_index, li, fid, poses[i], K, to_sun, leg.sun_elev_deg,
                                         leg.sun_az_deg, 1.0, leg.hours_since_first_leg)):
                    rows[k].append(val)
                g += 1; fid += 1
        plans.append(plan.summary())
    np.savez_compressed(os.path.join(sess, "meld_frames.npz"), **{k: np.asarray(v) for k, v in rows.items()})
    json.dump(dict(env_seed=seed, width=W, height=H, n_frames=g, complete=True, drives=plans,
                   terrain_resolution_m=RES), open(os.path.join(sess, "meld_session.json"), "w"))
    return sess, truth, rows


def test_plans():
    cfg = mdp.DriveConfig()
    kinds, elevs, n_frames = [], [], []
    for w in range(40):
        for plan in mdp.plan_world(11, w, cfg):
            kinds.append(plan.kind); n_frames.append(plan.n_frames)
            for li, leg in enumerate(plan.legs):
                elevs.append(leg.sun_elev_deg)
                assert 1.5 <= leg.sun_elev_deg <= 15.0
                for p, yaw in zip(leg.xy, leg.heading):
                    assert mdp.inside(p, cfg), "path left the map margin"
                    assert mdp.distance_to_edge(p, float(yaw), cfg) >= cfg.hard_min_ahead_m - 1e-6
                steps = np.linalg.norm(np.diff(leg.xy, axis=0), axis=1)
                # a repeated pass is offset sideways, so its steps stretch a little on the outside of curves
                assert steps.max() <= cfg.step_max_m * (1.0 if li == 0 else 1.3) + 1e-6
            if len(plan.legs) == 2:
                a, b = plan.legs
                daz = (b.sun_az_deg - a.sun_az_deg) % 360
                assert abs(daz - mdp.SUN_AZIMUTH_RATE_DEG_PER_HOUR * b.hours_since_first_leg) < 1e-6
                assert 6.0 <= b.hours_since_first_leg <= 168.0
    again = mdp.plan_world(11, 5, cfg)
    assert np.allclose(again[0].legs[0].xy, mdp.plan_world(11, 5, cfg)[0].legs[0].xy), "plans must be deterministic"
    e = np.array(elevs)
    share = [((e >= lo) & (e < hi)).mean() for lo, hi in cfg.sun_elev_bins_deg]
    print(f"  plans: {len(kinds)} drives, kinds {dict(zip(*np.unique(kinds, return_counts=True)))}, "
          f"mean frames/drive {np.mean(n_frames):.0f}, sun-elevation bin shares {np.round(share, 2)}")
    assert abs(mdp.SUN_AZIMUTH_RATE_DEG_PER_HOUR - 0.508) < 1e-3


def test_camera_math():
    for yaw, pitch, roll in [(0.3, 0.4, 0.0), (2.0, 0.25, 0.1), (-1.2, 0.6, -0.2)]:
        R = mdp.camera_rotation_usd(yaw, pitch, roll)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1) < 1e-12
        fwd = -R[:, 2]
        assert np.allclose(fwd, [math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), -math.sin(pitch)])
        assert R[2, 1] > 0, "camera up must point up"
    Rcv = mdp.usd_to_opencv_pose(mdp.pose_matrix(mdp.camera_rotation_usd(0.3, 0.4), np.zeros(3)))[:3, :3]
    assert Rcv[2, 2] < 0 and Rcv[2, 1] < 0          # OpenCV: +Z forward looks down, +Y points down
    s = mdp.sun_direction(7.0, 123.0)
    assert np.allclose(mdp.sun_angles(s), (7.0, 123.0))
    Wm = mdp.rotation_with_z(s)
    assert np.allclose(Wm[:, 2], s) and abs(np.linalg.det(Wm) - 1) < 1e-12
    K = mdp.intrinsics_from_fov(70.0, 512, 512)
    assert abs(2 * math.degrees(math.atan(256 / K[0, 0])) - 70.0) < 1e-9
    f = mdp.focal_length_for_fov(70.0, 3.6)
    assert abs(512 * f / 3.6 - K[0, 0]) < 1e-9      # same fx as OmniLRS computes from focal / aperture
    assert abs(mdp.sun_intensity(1750, 45, 45, 1.0) - 1750) < 1e-9
    print("  camera / sun math ok")


def test_convert_and_verify():
    root = tempfile.mkdtemp(prefix="meld_omni_")
    try:
        sess, truth, rows = write_raw_session(root)
        out = os.path.join(root, "dataset")
        drives = cd.convert_session(sess, out, verbose=True)
        assert len(drives) == 2
        g, acc, iou, n_shadow = 0, [], [], 0
        for ddir in sorted(drives):
            T = np.load(os.path.join(ddir, "poses.npy"))
            n = len(T)
            for k in range(n):
                m = cv2.imread(os.path.join(ddir, "shadow", f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
                d = cv2.imread(os.path.join(ddir, "depth", f"{k:06d}.png"), cv2.IMREAD_UNCHANGED)
                valid = d > 0
                geo, t = (m & 1) > 0, truth[g + k]
                acc.append((geo == t)[valid].mean())
                if t.sum() > 50:
                    iou.append((geo & t).sum() / max((geo | t).sum(), 1)); n_shadow += 1
            assert np.allclose(T[:, :3, :3] @ mdp.USD_TO_OPENCV, np.asarray(rows["T_wc_usd"])[g:g + n, :3, :3])
            r = vd.check_drive(ddir, tol=0.01)
            print(f"  verify {r['drive']}: {r['status']} median error {r['median_rel_err']:.4f}, "
                  f"between passes {r['cross_leg_err']:.4f}")
            assert r["status"] == "PASS", r
            assert np.isfinite(r["cross_leg_err"]) and r["cross_leg_err"] < 0.02, r
            g += n
        print(f"  shadow mask vs ray-marched truth: pixel accuracy {np.mean(acc):.3f}, "
              f"IoU {np.mean(iou):.3f} over {n_shadow} frames with shadow")
        assert np.mean(acc) > 0.95 and np.mean(iou) > 0.80
        # --- the verifier must catch a one-frame pose lag
        bad = sorted(drives)[0]
        T = np.load(os.path.join(bad, "poses.npy"))
        np.save(os.path.join(bad, "poses.npy"), np.concatenate([T[1:], T[-1:]]))
        r = vd.check_drive(bad, tol=0.01)
        print(f"  with poses shifted by one frame: {r['status']}, best hypothesis {r['best_hypothesis']}")
        assert r["status"] == "FAIL" and r["best_hypothesis"] == "pose_one_frame_early"
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    print("test_plans"); test_plans()
    print("test_camera_math"); test_camera_math()
    print("test_convert_and_verify"); test_convert_and_verify()
    print("ALL OMNILRS-SIDE TESTS PASSED")
