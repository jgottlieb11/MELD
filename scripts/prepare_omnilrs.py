import argparse
import json
from pathlib import Path

from meld.data import validate_entry
from meld.omnilrs import (drive_entries, drive_summary, extract_worlds, prepare_drive, shard_of, split_at_jumps,
                          temporal_gaps)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path, help="folder with meta.tar and s<seed>.tar shards")
    parser.add_argument("--work", required=True, type=Path, help="local folder for the extracted drives")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train", nargs="*", default=[], help="world ids, e.g. s000000_w0000")
    parser.add_argument("--val", nargs="*", default=[])
    parser.add_argument("--test", nargs="*", default=[], help="reserved worlds, written to test.jsonl")
    parser.add_argument("--image-size", type=int, default=384)
    args = parser.parse_args(argv)

    worlds = {"train": args.train, "val": args.val, "test": args.test}
    split_of = {}
    for split, ids in worlds.items():
        for world in ids:
            if world in split_of:
                raise SystemExit(f"{world} is in both {split_of[world]} and {split}")
            split_of[world] = split
    if not split_of:
        raise SystemExit("no worlds given")
    names = [split for split in worlds if worlds[split]]
    for number, first in enumerate(names):
        for second in names[number + 1:]:
            shared = {shard_of(w) for w in worlds[first]} & {shard_of(w) for w in worlds[second]}
            if shared:
                print(f"warning: {first} and {second} share seeds {sorted(shared)}; worlds of one seed may share generation settings")

    drives = extract_worlds(args.source, list(split_of), args.work)
    root = Path.cwd()
    output = args.output.resolve()
    splits = {split: [] for split in worlds}
    summary = {f"{split}_worlds": ids for split, ids in worlds.items()} | {"drives": {}}
    for name, folder in drives.items():
        entries = drive_entries(folder)
        pieces = split_at_jumps(entries)
        records = []
        for number, piece in enumerate(pieces):
            sequence_id = f"omnilrs_{name}" + (f"_part{number}" if len(pieces) > 1 else "")
            records += prepare_drive(piece, sequence_id, output, args.image_size, root)
        for number, record in enumerate(records):
            validate_entry(record, f"{name}:{number}")
        meta = json.loads((folder / "meta.json").read_text())
        summary["drives"][f"omnilrs_{name}"] = {
            **drive_summary(entries),
            "kind": meta["plan"]["kind"],
            "sequences": sorted({record["sequence_id"] for record in records}),
            "temporal_gaps": [list(gap) for gap in temporal_gaps(records)],
            "stats": meta.get("stats"),
        }
        splits[split_of[entries[0]["world"]]].extend(records)

    output.mkdir(parents=True, exist_ok=True)
    for split, records in splits.items():
        if not records:
            continue
        with (output / f"{split}.jsonl").open("w") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")
        print(f"{split}: {len(records)} frames in {len({r['sequence_id'] for r in records})} sequences")
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
