# MELD: LoRA pipeline (Md Siddique)

LoRA fine-tuning of V-JEPA 2.1 ViT-B with a DPT head, plus the OmniLRS scripts used to collect the training data.

## Install

```bash
pip install -r requirements.txt        # torch>=2.2, numpy, opencv-python-headless, timm, einops
git clone https://github.com/facebookresearch/vjepa2
git -C vjepa2 checkout 204698b
```

V-JEPA 2.1 ViT-B weights: `vjepa2_1_vitb_dist_vitG_384.pt` from the vjepa2 repo.

Data collection also needs [OmniLRS](https://github.com/AntoineRichard/OmniLRS) (NVIDIA Isaac Sim, Ubuntu with a GPU).

## Data

Rendered with OmniLRS:

- 100,578 frames, 510 drives, 255 terrains (51 seeds x 5 worlds)
- Each drive passes the same ground twice with the Sun moved
- Each frame has: RGB image, depth, shadow mask, camera pose
- Every drive was checked with `omnilrs/verify_drive.py` (top-level `omnilrs/` folder)

The data is too large for GitHub and is not included.
