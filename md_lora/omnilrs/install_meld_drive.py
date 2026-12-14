#!/usr/bin/env python3
"""
Install the MELD drive mode into an OmniLRS checkout.

    python install_meld_drive.py /path/to/OmniLRS            # install
    python install_meld_drive.py /path/to/OmniLRS --remove   # undo

It copies three files and adds four lines to src/environments_wrappers/__init__.py (a backup is kept).
Nothing in OmniLRS's existing modes changes: the new code only runs when the mode config has a
`meld_drive` section.
"""
import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MARK = "# >>> MELD drive mode (added by install_meld_drive.py)"
END = "# <<< MELD drive mode"
ANCHOR = 'if cfg["mode"]["name"] == "SDG":'
FILES = {
    "meld_drive.py": os.path.join("src", "environments_wrappers", "sdg", "meld_drive.py"),
    "meld_drive_plan.py": os.path.join("src", "environments_wrappers", "sdg", "meld_drive_plan.py"),
    "MELD_DRIVE.yaml": os.path.join("cfg", "mode", "MELD_DRIVE.yaml"),
}


def patch_text(text: str) -> str:
    """Insert the MELD branch right before OmniLRS's own SDG branch."""
    if MARK in text:
        return text
    lines = text.split("\n")
    for i, line in enumerate(lines):
        if line.strip() == ANCHOR:
            indent = line[: len(line) - len(line.lstrip())]
            # the comment line that precedes the anchor stays attached to OmniLRS's own branch
            block = [
                f"{indent}{MARK}",
                f'{indent}if cfg["mode"]["name"] == "SDG" and "meld_drive" in cfg["mode"]:',
                f"{indent}    from src.environments_wrappers.sdg.meld_drive import MELD_DriveSimulationManager",
                "",
                f"{indent}    return MELD_DriveSimulationManager(cfg, simulation_app), simulation_app",
                f"{indent}{END}",
                "",
            ]
            return "\n".join(lines[:i] + block + lines[i:])
    raise RuntimeError(f"could not find the line `{ANCHOR}` in src/environments_wrappers/__init__.py")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("omnilrs_dir")
    ap.add_argument("--remove", action="store_true")
    args = ap.parse_args()
    root = os.path.abspath(args.omnilrs_dir)
    init_py = os.path.join(root, "src", "environments_wrappers", "__init__.py")
    if not os.path.exists(init_py) or not os.path.exists(os.path.join(root, "run.py")):
        sys.exit(f"{root} does not look like an OmniLRS checkout (run.py / src/environments_wrappers missing)")

    text = open(init_py).read()
    if args.remove:
        new = remove_block(text)
        if new != text:
            open(init_py, "w").write(new)
        for dst in FILES.values():
            p = os.path.join(root, dst)
            if os.path.exists(p):
                os.remove(p)
        print("MELD drive mode removed.")
        return

    for src, dst in FILES.items():
        target = os.path.join(root, dst)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(HERE, src), target)
        print("copied", dst)
    new = patch_text(text)
    if new != text:
        backup = init_py + ".before_meld"
        if not os.path.exists(backup):
            shutil.copyfile(init_py, backup)
        open(init_py, "w").write(new)
        print("patched src/environments_wrappers/__init__.py (backup: __init__.py.before_meld)")
    else:
        print("src/environments_wrappers/__init__.py already patched")
    print("\nFirst test (20 frames, with a window so you can watch):")
    print("  pixi run python run.py mode=MELD_DRIVE environment=lunaryard_20m4SDG rendering=path_tracing "
          "mode.meld_drive.max_frames=20")


def remove_block(text: str) -> str:
    """Remove the inserted block (and the blank line after it)."""
    if MARK not in text:
        return text
    lines, out, i = text.split("\n"), [], 0
    while i < len(lines):
        if lines[i].strip() == MARK:
            while i < len(lines) and lines[i].strip() != END:
                i += 1
            i += 1                                  # skip END
            if i < len(lines) and lines[i].strip() == "":
                i += 1                              # skip the blank line added after the block
            continue
        out.append(lines[i])
        i += 1
    return "\n".join(out)


if __name__ == "__main__":
    main()
