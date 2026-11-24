import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from meld.data import load_depth


def luminance(path):
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255
    return rgb @ np.array([0.2126, 0.7152, 0.0722], np.float32)


def frame_stats(entry):
    light = luminance(entry["rgb"])
    shadow = np.asarray(Image.open(entry["shadow"])) > 0
    valid = load_depth(entry["depth"]).astype(np.float32) > 0
    lit = valid & ~shadow
    dark = valid & shadow
    return {
        "shadow_share": float(dark.sum() / max(valid.sum(), 1)),
        "lum_shadow": float(np.median(light[dark])) if dark.any() else None,
        "lum_lit": float(np.median(light[lit])) if lit.any() else None,
        "shadow_darker_than_lit_median": float((light[dark] < np.median(light[lit])).mean()) if dark.any() and lit.any() else None,
    }


def summarize(entries):
    stats = [frame_stats(entry) for entry in entries if entry.get("shadow")]
    def median(key):
        values = [s[key] for s in stats if s[key] is not None]
        return float(np.median(values)) if values else None
    return {
        "frames": len(entries),
        "frames_with_mask": len(stats),
        "median_shadow_share": median("shadow_share"),
        "median_lum_shadow": median("lum_shadow"),
        "median_lum_lit": median("lum_lit"),
        "median_shadow_darker_than_lit_median": median("shadow_darker_than_lit_median"),
    }


def save_figure(entries, path, count=6):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    picks = [entries[i] for i in np.linspace(0, len(entries) - 1, count).astype(int)]
    figure, axes = plt.subplots(count, 3, figsize=(12, 4 * count), squeeze=False)
    for row, entry in zip(axes, picks):
        rgb = np.asarray(Image.open(entry["rgb"]).convert("RGB"), dtype=np.float32) / 255
        shadow = np.asarray(Image.open(entry["shadow"])) > 0
        bright = np.clip(rgb * 4, 0, 1)
        overlay = bright.copy()
        overlay[shadow] = 0.5 * overlay[shadow] + 0.5 * np.array([1.0, 0.0, 0.0])
        name = f"{entry['sequence_id']} #{entry['frame_index']}"
        for axis, image, title in zip(row, (bright, overlay, shadow), ("RGB x4 brightness", "mask in red", "shadow mask")):
            axis.imshow(image, cmap="gray" if image.ndim == 2 else None)
            axis.set_title(f"{title}\n{name}", fontsize=9)
            axis.axis("off")
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=70)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--figure")
    parser.add_argument("--summary", type=Path, help="prepare_omnilrs summary.json, for the generator's own mask stats")
    args = parser.parse_args(argv)
    entries = [json.loads(line) for line in args.manifest.open() if line.strip()]
    print(json.dumps(summarize(entries), indent=2))
    if args.summary:
        drives = json.loads(args.summary.read_text())["drives"]
        agree = [d["stats"]["agree_dark_in_geo"] for d in drives.values() if "agree_dark_in_geo" in (d.get("stats") or {})]
        if agree:
            print(f"generator: share of geometric-shadow pixels that are also dark, median over {len(agree)} drives: "
                  f"{np.median(agree):.3f}")
    if args.figure:
        save_figure([e for e in entries if e.get("shadow")], args.figure)
        print("wrote", args.figure)


if __name__ == "__main__":
    main()
