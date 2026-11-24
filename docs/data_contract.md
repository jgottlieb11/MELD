# Data contract

Every dataset gets converted to a JSONL manifest, one line per frame. `meld.data.validate_entry` checks it.

| Field | Required | Notes |
|---|---|---|
| `sequence_id` | yes | One continuous traverse. Windows don't cross sequences. |
| `frame_index` | yes | Consecutive ints within a sequence. Windows don't cross gaps. |
| `rgb` | yes | Image path. |
| `depth` | yes | `.npz` (key `depth`), `.npy`, `.pfm` or image. z-depth in metres after `depth_scale`. |
| `features` | yes | V-JEPA tokens, `[576, C]` or `[24, 24, C]`, from the same 384x384 resize the loader uses. |
| `pose` | yes | 4x4 camera-to-world, OpenCV axes (x right, y down, z forward), metres. |
| `intrinsics` | yes | 3x3 K in pixels of the original image. |
| `intrinsics_resolution` | no | `[width, height]` for K. Defaults to the RGB size. |
| `depth_scale` | no | Multiplier to metres, e.g. `0.001` for mm PNGs. |
| `invalid_depth_value` | no | Raw value meaning no depth, e.g. `0`. |
| `shadow` | no | Shadow mask image. All false if missing. |

Paths are relative to the working directory. The loss ignores depth that's non-finite, <= 0.01 m or > `max_depth`.

## Checking a new dataset

Run `scripts/check_reprojection.py MANIFEST` first. It warps GT depth from frame i to i+k and reports the error for z-depth and ray-length depth. Right conventions give a median error of a few percent or less for z-depth; a wrong axis or pose direction gives 10%+.

## LuSNAR

`scripts/convert_lusnar.py data/raw/lusnar/Moon_1 --output data/lusnar.jsonl` reads the left camera and `Rover_pose.txt`. Conventions are from the paper (arXiv:2407.06512): body x forward, y right, z down; camera pitched 20 deg down at (1, -0.155, -1.5) m; f = 610.18 px at 1024x1024; sky depth 65504 is invalid. Not checked on real files yet.

## OmniLRS

Our OmniLRS export (see `notebooks/01_prepare_omnilrs.ipynb`):

- `meta.tar`: `_done/s<seed>.json`, `_done/environment.json` and `_heightmaps/s<seed>_w<world>.npy` (rock-free terrain, 0.025 m grid).
- `s<seed>.tar`: 5 worlds x 2 drives, each `s<seed>_w<world>_d<drive>/` with `meta.json`, `poses.npy` (camera-to-world, OpenCV), `frames.npz`, and `rgb/`, `depth/` (uint16 mm, 0 = invalid), `shadow/` (bit 1 geometric, bit 2 very dark; we use mask > 0) PNGs.
- `repeat` drives have two sun legs and the camera jumps 4-12 m back to the start for leg 2, so they're split into `_part0` / `_part1`. Frames with `valid_frame = False` are dropped.
- Both drives of a world share one world frame (checked against the heightmap) but stay separate sequences.
- `scripts/prepare_omnilrs.py SOURCE --train <worlds> --val <worlds>` extracts just those worlds and writes 384x384 RGB, float16 depth, shadow masks, `train.jsonl`, `val.jsonl` and `summary.json`. Use different seeds for train and val.
- `scripts/extract_features.py` caches frozen V-JEPA 2.1 tokens (`apiantonio/vjepa2.1-vit-base-384`, pinned revision) as float16 `[576, 768]` `.npy`, one frame at a time, in float32.
