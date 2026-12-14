# MELD

Memory-Enhanced Lunar Depth Estimation: depth from a rover camera, using memory of terrain seen before under different sunlight.

## What is in this repo

| Folder | What it is |
|---|---|
| `meld/`, `scripts/`, `configs/`, `notebooks/`, `tests/` | Depth head with memory (Base, MELD-K, MELD-G) trained on precomputed encoder features |
| `lora/` | LoRA fine-tuning of V-JEPA 2.1 ViT-B with a DPT depth head, end to end from images |
| `omnilrs/` | Scripts that render the lunar dataset in OmniLRS |

Note: there are two packages named `meld` (top level and `lora/meld/`). Run the LoRA commands from inside `lora/`.

## Requirements

- Python 3.10 or newer
- A GPU for training (CUDA)
- For the dataset only: [OmniLRS](https://github.com/AntoineRichard/OmniLRS) with NVIDIA Isaac Sim, on Linux with an RTX GPU

## Memory head (top-level code)

```bash
pip install -e .            # torch, numpy, Pillow, PyYAML, tqdm
python scripts/train.py --config configs/base.yaml
python scripts/train.py --config configs/meld_k.yaml    # starts from the Base checkpoint
python scripts/train.py --config configs/meld_g.yaml    # starts from the Base checkpoint
python scripts/evaluate.py --checkpoint <checkpoint.pt> --manifest data/manifests/val.jsonl
```

Data is read from JSONL manifests (`data/manifests/train.jsonl`, `val.jsonl`). Each line is one frame with
`sequence_id`, `frame_index`, `features` (precomputed encoder features), `rgb`, `depth`, `pose`, `intrinsics`,
and optionally `shadow`.

## LoRA (`lora/`)

```bash
pip install -r lora/requirements.txt     # torch>=2.2, numpy, opencv-python-headless, timm, einops
git clone https://github.com/facebookresearch/vjepa2 ~/vjepa2
git -C ~/vjepa2 checkout 204698b
wget https://dl.fbaipublicfiles.com/vjepa2/vjepa2_1_vitb_dist_vitG_384.pt -P ~
```

Train (from inside `lora/`). The default encoder is ViT-L, so pass `--encoder vitb` for ViT-B:

```bash
cd lora
python train.py --data /data/MELD-LunarDrives --out runs/base --variant none \
    --encoder vitb --lora_rank 8 \
    --vjepa_repo ~/vjepa2 --vjepa_ckpt ~/vjepa2_1_vitb_dist_vitG_384.pt
```

Quick code check without V-JEPA or a GPU: add `--dummy_backbone --epochs 1 --max_steps 20 --batch 1`.

## Data (`omnilrs/`)

The dataset is rendered with OmniLRS (`lunaryard_20m4SDG` environment, path tracing). It is too large for GitHub and is not included.

**Size:** 100,578 frames, 510 drives, 255 terrains (51 seeds x 5 worlds). About 200 frames per drive.

**How it is made:** a rover camera drives over a 20 m x 20 m lunar terrain with rocks. It drives over the same
ground twice, and between the two passes the Sun moves (low sun, as at the lunar south pole), so shadows change.

**Split:** by terrain. Every 10th world is validation, the rest is training, so no validation terrain is seen in training.

**Files, one folder per drive (`s<seed>_w<world>_d<drive>/`):**

| File | Content |
|---|---|
| `rgb/000000.png` | 512 x 512 RGB image, 8-bit |
| `depth/000000.png` | depth in millimetres, uint16; 0 = no surface (sky) |
| `shadow/000000.png` | shadow mask; use `mask > 0` as shadow |
| `poses.npy` | camera-to-world 4x4 per frame, OpenCV axes (+X right, +Y down, +Z forward) |
| `frames.npz` | per frame: pass, Sun direction, Sun elevation and azimuth, time |
| `meta.json` | camera intrinsics K, image size, shadow and brightness statistics |

**How to make it:**

```bash
python omnilrs/install_meld_drive.py /path/to/OmniLRS          # adds the MELD drive mode to OmniLRS
python omnilrs/collect.py --omnilrs /path/to/OmniLRS --out /data/MELD-LunarDrives --seeds 0 51 --worlds_per_seed 5
python omnilrs/verify_drive.py /data/MELD-LunarDrives            # checks depth, poses and intrinsics agree
```

`collect.py` renders, converts and checks each seed, and can be run again after a crash (finished seeds are skipped).
Every drive in the dataset passed `verify_drive.py`.
