import argparse
import glob
import json

import numpy as np


GROUPS = ("overall", "shadow", "lit", "shadow_seen", "shadow_never", "overall_scaled", "shadow_scaled", "lit_scaled")


def blocks(per_window, size):
    units = {}
    for window in per_window:
        unit = units.setdefault(f"{window['terrain']}:{window['frame'][1] // size}", {})
        for group in GROUPS:
            if group in window:
                total = unit.setdefault(group, {"relative": 0.0, "pixels": 0})
                total["relative"] += window[group][0]
                total["pixels"] += window[group][1]
    return units


def load(patterns, cluster=False, block=None):
    files = sorted({path for pattern in patterns for path in glob.glob(pattern)})
    if not files:
        raise SystemExit(f"no files match {patterns}")
    terrains = {}
    for path in files:
        result = json.load(open(path))
        per_terrain = blocks(result["per_window"], block) if block else result.get("per_terrain")
        if per_terrain is None:
            raise SystemExit(f"{path} has no per_terrain totals; re-run scripts.evaluate")
        for terrain, groups in per_terrain.items():
            terrain = terrain.split("_")[0] if cluster else terrain
            for group, total in groups.items():
                into = terrains.setdefault(terrain, {}).setdefault(group, np.zeros(2))
                into += (total["relative"], total["pixels"])
    return files, terrains


def matrix(terrains, names, group):
    return np.array([terrains[name].get(group, np.zeros(2)) for name in names])


def absrel(totals, picks):
    chosen = totals[picks].sum(axis=-2)
    return chosen[..., 0] / np.maximum(chosen[..., 1], 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Paired terrain bootstrap: relative AbsRel gain of A over B")
    parser.add_argument("--a", nargs="+", required=True, help="eval JSONs of the model (globs ok, seeds pooled)")
    parser.add_argument("--b", nargs="+", required=True, help="eval JSONs of the reference, e.g. Base")
    parser.add_argument("--groups", nargs="+", default=["overall", "shadow", "lit", "shadow_seen", "shadow_never"])
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output")
    parser.add_argument("--cluster", action="store_true", help="resample physical terrains (name before the first _), e.g. POLAR")
    parser.add_argument("--block", type=int, help="resample blocks of this many consecutive frames instead of terrains")
    args = parser.parse_args(argv)

    files_a, a = load(args.a, args.cluster, args.block)
    files_b, b = load(args.b, args.cluster, args.block)
    names = sorted(set(a) & set(b))
    if set(a) ^ set(b):
        print(f"note: {len(set(a) ^ set(b))} terrains are only in one model and are skipped")
    rng = np.random.default_rng(args.seed)
    picks = rng.integers(0, len(names), size=(args.samples, len(names)))
    everything = np.arange(len(names))[None]

    results = {"a": files_a, "b": files_b, "units": len(names), "block": args.block, "samples": args.samples, "gain": {}}
    gains = {}
    for group in args.groups:
        ma, mb = matrix(a, names, group), matrix(b, names, group)
        if not mb[:, 1].sum():
            continue
        point = 1 - absrel(ma, everything)[0] / absrel(mb, everything)[0]
        draws = 1 - absrel(ma, picks) / absrel(mb, picks)
        gains[group] = draws
        low, high = np.percentile(draws, [2.5, 97.5])
        results["gain"][group] = {"estimate": point, "low": low, "high": high, "p_not_better": float(np.mean(draws <= 0))}
        print(f"{group:>13}: gain {point:+.1%}  95% CI [{low:+.1%}, {high:+.1%}]  P(gain<=0) {np.mean(draws <= 0):.3f}")
    if "shadow_seen" in gains and "shadow_never" in gains:
        point = results["gain"]["shadow_seen"]["estimate"] - results["gain"]["shadow_never"]["estimate"]
        draws = gains["shadow_seen"] - gains["shadow_never"]
        low, high = np.percentile(draws, [2.5, 97.5])
        results["delta_mem"] = {"estimate": point, "low": low, "high": high, "p_not_positive": float(np.mean(draws <= 0))}
        print(f"{'delta_mem':>13}: {100 * point:+.1f} pp  95% CI [{100 * low:+.1f}, {100 * high:+.1f}]")
    if args.output:
        with open(args.output, "w") as handle:
            json.dump(results, handle, indent=2, default=float)


if __name__ == "__main__":
    main()
