"""Paper figures: joint architecture diagram, and shadow AbsRel on seen-before vs never-seen pixels."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

NAMES = {"base": "Base", "swap": "Swap-in (no training)", "meld_k": "MELD-K", "meld_g": "MELD-G"}
COLOURS = {"base": "#7f7f7f", "swap": "#9ecae1", "meld_k": "#e6550d", "meld_g": "#3182bd"}


def box(axis, x, y, w, h, text, colour, size=9):
    axis.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                  facecolor=colour, edgecolor="black", linewidth=1))
    axis.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size)


def arrow(axis, start, end, style="-|>"):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=12, linewidth=1, color="black"))


def architecture(path):
    figure, axis = plt.subplots(figsize=(13, 5.2))
    axis.set_xlim(0, 13)
    axis.set_ylim(0, 5.2)
    axis.axis("off")
    frozen, trained, shared = "#d9d9d9", "#fdd0a2", "#c6dbef"
    box(axis, 0.1, 3.9, 1.8, 0.9, "current RGB\nframe t", "white")
    box(axis, 0.1, 1.6, 1.8, 1.3, "8 earlier frames\n(other sun, same\nterrain) + poses, K", "white")
    box(axis, 2.4, 2.4, 2.0, 1.6, "V-JEPA 2.1 ViT-B\n(frozen, shared)\n24×24×768 tokens", frozen)
    arrow(axis, (1.9, 4.35), (2.4, 3.6))
    arrow(axis, (1.9, 2.25), (2.4, 2.8))
    box(axis, 5.2, 4.1, 2.6, 0.8, "Base: current tokens only", "white")
    box(axis, 5.2, 2.55, 2.6, 1.15, "MELD-K: feature memory\nq·k cosine, top-5 retrieval\nover history tokens", trained)
    box(axis, 5.2, 0.55, 2.6, 1.55, "MELD-G: geometric memory\nBase depth of lit history\n→ 3D points → reproject\ninto current view", trained)
    for y in (4.5, 3.1, 1.3):
        arrow(axis, (4.4, 3.2), (5.2, y))
    box(axis, 8.5, 1.6, 1.7, 1.9, "gated residual\nF + g ⊙ W·M\n(W = 0 at start)", trained)
    arrow(axis, (7.8, 3.1), (8.5, 2.9))
    arrow(axis, (7.8, 1.3), (8.5, 2.1))
    box(axis, 10.7, 2.1, 1.6, 1.2, "depth head\n(frozen,\nfrom Base)", shared)
    arrow(axis, (7.8, 4.5), (11.5, 3.3))
    arrow(axis, (10.2, 2.55), (10.7, 2.7))
    box(axis, 10.75, 0.5, 1.5, 0.8, "metric depth\n384×384", "white")
    arrow(axis, (11.5, 2.1), (11.5, 1.3))
    for x, colour, label in ((0.2, frozen, "frozen"), (1.5, trained, "trained"), (2.8, shared, "trained once in Base, then frozen")):
        axis.add_patch(FancyBboxPatch((x, 0.15), 0.3, 0.25, boxstyle="square,pad=0", facecolor=colour, edgecolor="black"))
        axis.text(x + 0.4, 0.27, label, va="center", fontsize=8)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def seen_never(summary_path, path):
    summary = json.loads(Path(summary_path).read_text())["summary"]
    rows = [e for e in summary if e["memory"] == "normal" and e.get("shadow_seen_absrel") is not None]
    if not rows:
        raise SystemExit("no seen-before / never-seen metrics in the summary; evaluate without --no-labels")
    groups = [("shadow_seen_absrel", "seen lit before,\nnow shadowed"), ("shadow_never_absrel", "never seen lit"),
              ("lit_absrel", "lit now")]
    figure, axis = plt.subplots(figsize=(7, 4))
    width = 0.8 / len(rows)
    for i, e in enumerate(rows):
        xs = [g + (i - (len(rows) - 1) / 2) * width for g in range(len(groups))]
        axis.bar(xs, [e[key] for key, _ in groups], width, yerr=[e.get(f"{key}_std", 0) for key, _ in groups],
                 color=COLOURS.get(e["model"], "#cccccc"), label=f"{NAMES.get(e['model'], e['model'])} (n={e['seeds']})",
                 capsize=3)
    axis.set_xticks(range(len(groups)), [label for _, label in groups])
    axis.set_ylabel("AbsRel (lower is better)")
    axis.legend(fontsize=8)
    axis.grid(axis="y", alpha=0.3)
    figure.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--architecture", help="PNG path for the architecture diagram")
    parser.add_argument("--summary", help="summary.json written by scripts.compare")
    parser.add_argument("--seen-never", help="PNG path for the seen-before / never-seen bar chart")
    args = parser.parse_args()
    if args.architecture:
        architecture(args.architecture)
        print("wrote", args.architecture)
    if args.summary and args.seen_never:
        seen_never(args.summary, args.seen_never)
        print("wrote", args.seen_never)


if __name__ == "__main__":
    main()
