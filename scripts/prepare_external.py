import argparse
import json
from pathlib import Path

from meld.data import validate_entry
from meld.external import change3_entries, polar_stereo_entries, prepare_square, shoemaker_entries


def write(records, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=("shoemaker", "change3", "polar"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, help="folder for the 384 test set (test.jsonl)")
    parser.add_argument("--raw-manifest", type=Path, help="also write a manifest of the original files, for checks")
    parser.add_argument("--image-size", type=int, default=384)
    parser.add_argument("--aperture-mm", type=float, default=20.955, help="Shoemaker horizontal sensor width")
    parser.add_argument("--convention", choices=("usd", "opencv"), default="usd", help="Shoemaker camera axes")
    parser.add_argument("--fx", type=float, help="Chang'e-3 focal length in pixels at full resolution, if known")
    parser.add_argument("--limit", type=int, help="only the first N frames (pilot)")
    parser.add_argument("--ground-truth", type=Path, help="POLAR: GroundTruth_RectifiedRangeMaps folder")
    parser.add_argument("--exposure", type=int, default=512, help="POLAR: exposure in ms")
    parser.add_argument("--calibration", type=Path, help="POLAR: stereo.calibration for terrains without one")
    parser.add_argument("--work", type=Path, default=Path("/content/raw/polar_rectified"), help="POLAR: rectified full-size files")
    args = parser.parse_args(argv)

    if args.dataset == "shoemaker":
        entries = shoemaker_entries(args.source, args.aperture_mm, args.convention)
    elif args.dataset == "change3":
        entries = change3_entries(args.source, args.fx)
    else:
        terrains = sorted(p for p in args.source.iterdir() if p.is_dir() and p.name.startswith("Terrain"))
        entries = [e for t in terrains for e in polar_stereo_entries(t, args.ground_truth, args.work, args.exposure, calibration=args.calibration)]
        if not entries:
            raise SystemExit(f"no POLAR frames found under {args.source}")
    if args.limit:
        entries = entries[:args.limit]
    if args.raw_manifest:
        write(entries, args.raw_manifest)
        print(f"raw: {len(entries)} frames -> {args.raw_manifest}")
    if args.output:
        records = prepare_square(entries, args.output.resolve(), args.image_size, Path.cwd())
        for number, record in enumerate(records):
            validate_entry(record, f"{args.dataset}:{number}")
        write(records, args.output / "test.jsonl")
        print(f"test: {len(records)} frames in {len({r['sequence_id'] for r in records})} sequences -> {args.output}")


if __name__ == "__main__":
    main()
