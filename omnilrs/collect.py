#!/usr/bin/env python3
"""
Collect the MELD training set with OmniLRS, a few worlds at a time, safely restartable.

    python collect.py --omnilrs ~/OmniLRS --out /data/MELD-LunarDrives --seeds 0 51 --worlds_per_seed 5

For every seed it
  1. starts OmniLRS in MELD drive mode (a fresh process per seed, so memory is released),
  2. converts the raw frames to the MELD format        (convert_drive.py),
  3. checks depth / pose / intrinsics agree            (verify_drive.py),
  4. deletes the raw frames if everything passed, and writes <out>/_done/s<seed>.json.
Run the same command again after a crash or a reboot: finished seeds are skipped.
It stops at the first seed that fails the check, and keeps that seed's raw frames for inspection.

One seed with 5 worlds is about 2,000 frames (10 drives of ~200 frames). 51 seeds are about 100,000 frames.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import convert_drive as cd  # noqa: E402
import verify_drive as vd  # noqa: E402

SIM_CMD = ("pixi run python run.py mode=MELD_DRIVE environment=lunaryard_20m4SDG rendering=path_tracing "
           "environment.seed={seed} mode.meld_drive.num_worlds={worlds} mode.generation_settings.data_dir={raw}")


def find_session(raw: str):
    for p in sorted(glob.glob(os.path.join(raw, "**", "meld_session.json"), recursive=True)):
        if json.load(open(p)).get("complete"):
            return os.path.dirname(p)
    return None


def save_environment(omni: str, path: str, args) -> None:
    """Record exactly which software made the data (for the paper's reproducibility section)."""
    import hashlib
    import platform

    def run(cmd):
        try:
            return subprocess.run(cmd, shell=True, cwd=omni, capture_output=True, text=True, timeout=60).stdout.strip()
        except Exception as err:  # pragma: no cover
            return f"unavailable: {err}"

    code = {os.path.basename(f): hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
            for f in sorted(glob.glob(os.path.join(HERE, "*.py")) + glob.glob(os.path.join(HERE, "*.yaml")))}
    info = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), command=" ".join(sys.argv), sim_cmd=args.sim_cmd,
                omnilrs_commit=run("git rev-parse HEAD"), omnilrs_changes=run("git status --short"),
                omnilrs_diff=run("git diff"), isaacsim=run("pixi list 2>/dev/null | grep -i isaacsim"),
                gpu=run("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader"),
                os=platform.platform(), python=platform.python_version(), meld_code_sha256=code)
    old = json.load(open(path)) if os.path.exists(path) else []
    old = old if isinstance(old, list) else [old]
    json.dump(old + [info], open(path, "w"), indent=1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--omnilrs", required=True, help="OmniLRS folder (after install_meld_drive.py)")
    ap.add_argument("--out", required=True, help="dataset folder")
    ap.add_argument("--seeds", type=int, nargs=2, required=True, metavar=("FIRST", "LAST"), help="LAST is not included")
    ap.add_argument("--worlds_per_seed", type=int, default=5)
    ap.add_argument("--headless", action="store_true", help="no window (adds rendering.renderer.headless=True)")
    ap.add_argument("--keep_raw", action="store_true")
    ap.add_argument("--tol", type=float, default=0.01)
    ap.add_argument("--lag", type=int, default=2, help="renderer delay to try first (measured 2 on the first test run)")
    ap.add_argument("--sim_cmd", default=SIM_CMD, help="command template; {seed} {worlds} {raw} are filled in")
    args = ap.parse_args(argv)

    omni, out = os.path.abspath(os.path.expanduser(args.omnilrs)), os.path.abspath(os.path.expanduser(args.out))
    done_dir = os.path.join(out, "_done")
    os.makedirs(done_dir, exist_ok=True)
    save_environment(omni, os.path.join(done_dir, "environment.json"), args)
    last_lag = args.lag
    for seed in range(args.seeds[0], args.seeds[1]):
        marker = os.path.join(done_dir, f"s{seed:06d}.json")
        if os.path.exists(marker):
            print(f"seed {seed}: already done, skipping")
            continue
        raw = os.path.join(omni, "data_meld_raw", f"s{seed:06d}")
        shutil.rmtree(raw, ignore_errors=True)                             # leftovers of an interrupted run
        for d in glob.glob(os.path.join(out, f"s{seed:06d}_w*")):
            shutil.rmtree(d)
        cmd = args.sim_cmd.format(seed=seed, worlds=args.worlds_per_seed, raw=shlex.quote(raw))
        if args.headless:
            cmd += " rendering.renderer.headless=True"
        print(f"seed {seed}: {cmd}", flush=True)
        t0 = time.time()
        code = subprocess.call(cmd, shell=True, cwd=omni)
        session = find_session(raw)
        if session is None:
            print(f"seed {seed}: the simulator did not finish (exit code {code}). Fix the problem and run again.")
            return 1
        # The renderer may hand over each image a fixed number of records late (measured: 2 on Isaac Sim 5.1).
        # Convert with the last known delay; if the check says another delay fits, convert again with it.
        tried, lag_used, results, drives = [], None, [], []
        for lag in dict.fromkeys([last_lag, 0, 1, 2, 3, 4]):
            tried.append(lag)
            for d in drives:
                shutil.rmtree(d, ignore_errors=True)
            drives = cd.convert_session(session, out, verbose=False, lag=lag)
            results = [vd.check_drive(d, args.tol) for d in drives]
            ok = all(r["status"] != "FAIL" for r in results)
            print(f"  lag {lag}: " + ", ".join(f"{r['drive']} {r['status']}" + (f" {r['median_rel_err']:.4f}"
                  if "median_rel_err" in r else "") for r in results), flush=True)
            if ok:
                lag_used = lag
                break
        if lag_used is None:
            print(f"seed {seed}: the depth/pose check FAILED (tried lag {tried}); best explanation: "
                  f"{results[0].get('best_hypothesis') if results else '?'}. Raw frames kept in {raw}. Stopping.")
            for d in drives:
                shutil.rmtree(d, ignore_errors=True)
            return 1
        last_lag = lag_used
        n = sum(json.load(open(os.path.join(d, "meta.json")))["n_frames"] for d in drives)
        json.dump(dict(seed=seed, drives=[os.path.basename(d) for d in drives], frames=n,
                       minutes=round((time.time() - t0) / 60, 1),
                       lag=lag_used, median_rel_err=[r.get("median_rel_err") for r in results]),
                  open(marker, "w"), indent=1)
        if not args.keep_raw:
            shutil.rmtree(raw, ignore_errors=True)
        total = sum(json.load(open(m))["frames"] for m in glob.glob(os.path.join(done_dir, "s*.json")))
        print(f"seed {seed}: {len(drives)} drives, {n} frames in {(time.time() - t0) / 60:.1f} min. Dataset total: {total} frames", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
