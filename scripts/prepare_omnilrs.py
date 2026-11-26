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
    parser.add_argument("--train", nargs="+", required=True, help="world ids, e.g. s000000_w0000")
    parser.add_argument("--val", nargs="*", default=[])
    parser.add_argument("--image-size", type=int, default=384)
    args = parser.parse_args(argv)

    if set(args.train) & set(args.val):
        raise SystemExit(f"worlds in both splits: {sorted(set(args.train) & set(args.val))}")
    shared = {shard_of(w) for w in args.train} & {shard_of(w) for w in args.val}
    if shared:
        print(f"warning: train and val share seeds {sorted(shared)}; worlds of one seed may share generation settings")

    drives = extract_worlds(args.source, args.train + args.val, args.work)
    root = Path.cwd()
    output = args.output.resolve()
    splits = {"train": [], "val": []}
    summary = {"train_worlds": args.train, "val_worlds": args.val, "drives": {}}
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
        splits["train" if entries[0]["world"] in args.train else "val"].extend(records)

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
