# MELD

Memory-Enhanced Lunar Depth Estimation.

- `lora/`: LoRA fine-tuning of V-JEPA 2.1 ViT-B with a DPT depth head
- `omnilrs/`: scripts used to make the training data in OmniLRS

## Install

```bash
pip install -r lora/requirements.txt
git clone https://github.com/facebookresearch/vjepa2
```

Making the data also needs [OmniLRS](https://github.com/AntoineRichard/OmniLRS) (Isaac Sim, Linux with a GPU).

## Data

- 100,578 frames from 255 simulated lunar terrains
- Each frame has an RGB image, depth, a shadow mask and the camera pose
- The data is too large for GitHub and is not included
