import argparse
import json
import re
import sys
from collections import defaultdict

from meld.data import SequenceDataset

DRIVE = re.compile(r"(?P<terrain>s\d+_w\d+)_d(?P<drive>\d+)")


def describe(manifest, history):
    terrains = defaultdict(lambda: {"drives": set(), "sequences": set(), "frames": 0, "windows": 0})
    with open(manifest) as handle:
        for line in handle:
            if not line.strip():
                continue
            entry = json.loads(line)
            match = DRIVE.search(entry["sequence_id"])
            if match is None:
                raise ValueError(f"cannot read terrain and drive from {entry['sequence_id']}")
            terrain = entry.get("terrain", match["terrain"])
            if match["terrain"] != terrain:
                raise ValueError(f"{entry['sequence_id']} does not belong to terrain {terrain}")
            terrains[terrain]["drives"].add(int(match["drive"]))
            terrains[terrain]["sequences"].add(entry["sequence_id"])
            terrains[terrain]["frames"] += 1
    data = SequenceDataset(manifest, history)
    for window in data.windows:
        names = {DRIVE.search(item["sequence_id"])["terrain"] for item in window}
        sequences = {item["sequence_id"] for item in window}
        if len(names) != 1 or len(sequences) != 1:
            raise ValueError(f"window crosses sequences: {sorted(sequences)}")
        terrains[names.pop()]["windows"] += 1
    return terrains, len(data)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--memory", help="manifest the memory modules train on, must not overlap train or val")
    parser.add_argument("--test", help="reserved test manifest, must not overlap any other split")
    parser.add_argument("--history", type=int, default=8)
    parser.add_argument("--drives", type=int, default=2)
    parser.add_argument("--expect-val-windows", type=int)
    args = parser.parse_args()

    problems = []
    splits = {}
    manifests = [("train", args.train), ("val", args.val), ("memory", args.memory), ("test", args.test)]
    manifests = [(name, path) for name, path in manifests if path]
    for name, manifest in manifests:
        terrains, windows = describe(manifest, args.history)
        splits[name] = terrains
        print(f"{name}: {len(terrains)} terrains, {sum(t['frames'] for t in terrains.values())} frames, {windows} windows")
        for terrain, info in sorted(terrains.items()):
            print(f"  {terrain}  drives {sorted(info['drives'])}  sequences {len(info['sequences'])}  frames {info['frames']}  windows {info['windows']}")
            if len(info["drives"]) != args.drives:
                problems.append(f"{name} {terrain} has drives {sorted(info['drives'])}")
        if name == "val" and args.expect_val_windows is not None and windows != args.expect_val_windows:
            problems.append(f"val has {windows} windows, expected {args.expect_val_windows}")

    names = list(splits)
    for number, first in enumerate(names):
        for second in names[number + 1:]:
            shared = set(splits[first]) & set(splits[second])
            if shared:
                problems.append(f"terrains in both {first} and {second}: {sorted(shared)}")
            seeds = {t.split("_")[0] for t in splits[first]} & {t.split("_")[0] for t in splits[second]}
            if seeds:
                print(f"note: {first} and {second} share seeds {sorted(seeds)}")
    print("problems:", problems or "none")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
