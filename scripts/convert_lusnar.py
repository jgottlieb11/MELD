import argparse
import json
from pathlib import Path

from meld.data import validate_entry
from meld.lusnar import CAMERA_PITCH_DOWN_DEG, scene_entries


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("scenes", nargs="+", type=Path, help="scene folders containing Rover_pose.txt")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--left", default="image1", help="left-camera folder name")
    parser.add_argument("--features-root", default="data/features/lusnar")
    parser.add_argument("--pitch-down-deg", type=float, default=CAMERA_PITCH_DOWN_DEG)
    parser.add_argument("--max-pose-gap-ms", type=float, default=50.0)
    args = parser.parse_args(argv)

    entries = []
    for scene in args.scenes:
        found, stats = scene_entries(scene, args.left, args.features_root, args.pitch_down_deg, args.max_pose_gap_ms)
        sequences = len({entry["sequence_id"] for entry in found})
        print(f"{scene.name}: {len(found)} frames in {sequences} sequence(s); {stats}")
        entries.extend(found)
    if not entries:
        raise SystemExit("no frames converted")
    for number, entry in enumerate(entries):
        validate_entry(entry, f"entry {number}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as handle:
        for entry in entries:
            handle.write(json.dumps(entry) + "\n")
    print(f"wrote {len(entries)} frames to {args.output}")


if __name__ == "__main__":
    main()
