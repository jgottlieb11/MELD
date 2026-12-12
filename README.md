# MELD

**Memory-Enhanced Lunar Depth Estimation**

Justin Gottlieb, Md Siddique and Victor Yang, Columbia University

A rover near the lunar poles drives under a low sun, and large parts of each image fall into shadow that is nearly black. A single frame says little about the depth of that ground. The same ground, however, may have been photographed earlier under a different sun, when it was lit. MELD keeps a short history of such frames and uses it to estimate metric depth in the shadowed parts of the current frame.

We compare a single-frame model with three ways of using history on held-out OmniLRS terrains, and we split the shadow error by whether the ground was actually seen lit in the history. On 1,694 test windows from 12 held-out terrains, MELD-G+D lowers shadow AbsRel by 5.4% and the error on recalled ground by 20.4%, with lit error unchanged. The gain grows with the share of the shadow that was seen before, it appears only after sun changes above about 60°, and it mostly disappears when the history comes from another terrain.

## Models

All models share a frozen V-JEPA 2.1 ViT-B/16 encoder (`apiantonio/vjepa2.1-vit-base-384`, 24×24 tokens) and the same convolutional depth head with a Softplus output in metres.

| Model | Memory | Trainable parameters |
| --- | --- | ---: |
| Base | None | 2.65M |
| MELD-K | Query/key/value retrieval over the tokens of 8 history frames, top-5, gated residual | 1.57M |
| MELD-G | Lit history tokens lifted to 3D with Base depth and camera poses, projected into the current view with a z-buffer, added to dark current tokens through a gate | 1.77M |
| MELD-G+D | MELD-G plus a per-pixel fusion of its depth with Swap-in depth | 2.9k |
| Swap-in | Base depth reprojected from lit history pixels onto dark current pixels | 0 |

MELD-K and MELD-G start from the Base checkpoint of the same seed, keep the head frozen and initialise the memory branch at zero, so with memory off they give exactly the Base output. MELD-G+D trains only the fusion, whose last layer starts with zero weights and a bias of −5, so it starts out as MELD-G. The models are in `meld/models/` (`MELDGD` and the hybrid `MELDGSwap` are in `meld_g.py`).

## Data

| Set | Terrains | Frames | Evaluation windows |
| --- | ---: | ---: | --- |
| OmniLRS train | 225 | ~88.5k | |
| OmniLRS validation | 10 | 3,931 | 845 cross-light (7 terrains) |
| OmniLRS test | 20 | 7,850 | 1,694 cross-light (12 terrains) |
| LunarSim Shoemaker | 1 drive | 2,000 | history from earlier frames of the drive |
| POLAR Stereo | 12 | 284 | history from the other lamp angles |
| Chang'e-3 | | 168 | single images |

The [OmniLRS](https://github.com/OmniLRS/OmniLRS) export has 255 terrains with two drives each under different sun positions, with 512×512 RGB, depth in mm, shadow masks, poses and intrinsics. Splits are by terrain. A window is 8 history frames plus the current frame. For the memory models the history comes from the other drive of the same terrain, within 2 m and 30° of the current camera, with the sun moved by at least 5°. The three external sets are used only for testing.

## Evaluation

We report AbsRel, RMSE and δ1 accumulated over all valid pixels, and separately over lit and shadowed pixels. Shadowed pixels are split into seen-before (the point projects onto a lit history pixel at the same true depth, within 5%) and never-seen. These labels use ground truth and are never given to the models. Every memory model is also scored with shuffled history (another terrain), fully shuffled history (images and poses from another terrain) and no history.

Paired 95% intervals come from resampling test terrains (`scripts/bootstrap.py`, 10,000 draws), or 100-frame blocks of the drive on Shoemaker. On the external sets we also report AbsRel after per-image median scaling, since metric scale does not carry over between cameras. The test split and the external sets were each scored once, after all choices had been made on validation data.

## Results

OmniLRS test, mean over 3 seeds. Gains are the change in shadow AbsRel relative to Base, with terrain-bootstrap 95% intervals.

| Model | AbsRel | Lit | Shadow | Seen-before | Never-seen | Shadow gain |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Base | 0.124 | 0.094 | 0.153 | 0.139 | 0.157 | |
| Base + lighting augmentation | 0.124 | 0.098 | 0.149 | 0.141 | 0.151 | +2.4% |
| Swap-in | 0.124 | 0.094 | 0.152 | 0.114 | 0.164 | +0.7% [−5.3, 6.3] |
| Hybrid (MELD-G + Swap-in) | 0.123 | 0.094 | 0.150 | 0.113 | 0.162 | +1.8% |
| MELD-K | 0.118 | 0.093 | 0.141 | 0.124 | 0.147 | +7.4% [−2.4, 15.3] |
| MELD-G | 0.121 | 0.094 | 0.147 | 0.124 | 0.155 | +3.5% [−1.8, 9.7] |
| MELD-G+D | 0.120 | 0.093 | 0.144 | 0.111 | 0.155 | +5.4% [0.5, 11.5] |

- MELD-G+D is the only model whose shadow gain over Base is significant. It beats Swap-in by 4.8% [3.0, 8.2] and the hybrid by 3.7% [1.4, 7.8].
- Swap-in recovers seen-before ground almost as well (+18.2%) but loses 4.3% on never-seen pixels, where it pastes history depth that does not belong. The learned fusion avoids most of that loss.
- With shuffled history the seen-before gain of MELD-G+D falls from 20.3% to 6.2%, and to 3.0% with fully shuffled history.
- MELD-K's gain is spread evenly over seen-before and never-seen pixels and varies a lot across terrains, which suggests it uses the history as scene context and does not recall specific ground.
- The gain of MELD-G+D rises from −1.1% in windows where almost none of the shadow was seen before to +37.2% where more than 75% was.
- Validation overstated the gain (+16.8%) because one of its seven cross-light terrains dominated the shadow pixels.

Median-scaled AbsRel (overall / shadow) on the external sets, mean over 3 seeds.

| Model | Shoemaker | POLAR | Chang'e-3 |
| --- | --- | --- | ---: |
| Base | 0.289 / 0.290 | 0.201 / 0.207 | 0.235 |
| MELD-G+D | 0.279 / 0.282 | 0.201 / 0.207 | |
| Depth Anything V2 | 0.108 / 0.116 | 0.057 / 0.049 | 0.107 |
| MoGe-2 | 0.067 / 0.070 | 0.029 / 0.028 | 0.089 |
| VGGT | 0.071 / 0.073 | 0.030 / 0.031 | 0.100 |

Our models are trained only on OmniLRS and do not transfer well. The zero-shot models are 2.6 to 7 times better on the external sets, while on OmniLRS they are 45 to 50% worse than ours. On POLAR, no shadow pixel is darker than the 0.1 threshold that decides where memory is used, so the memory models return exactly the Base output. With a threshold of 0.3, chosen after the main evaluation, MELD-G+D improves shadow AbsRel on POLAR by 10.6% [8.1, 13.4].

On a T4, MELD-G+D takes 59.7 ms per window against 46.0 ms for Base and stores 10 MB of history per window.

The full write-up, with ablations, the feature-similarity analysis and qualitative examples, is in the accompanying paper.

## Repository

| Path | Contents |
| --- | --- |
| `meld/omnilrs.py`, `meld/external.py` | Readers for OmniLRS, Shoemaker, POLAR Stereo (with rectification) and Chang'e-3 |
| `meld/data.py` | Manifests, windows and cross-light history selection |
| `meld/features.py` | Frozen V-JEPA encoder |
| `meld/geometry.py` | Projection, reprojection and z-buffer |
| `meld/models/` | Base, MELD-K, MELD-G, MELD-G+D, hybrid, Swap-in, and the U-Net and ResNet-50 baselines |
| `meld/visibility.py` | Seen-before and never-seen labels (evaluation only) |
| `meld/augment.py` | Darkening augmentation for the augmented Base |
| `meld/baselines.py`, `meld/zero_shot.py` | Mean depth, flat ground, Depth Anything V2, MoGe-2 and VGGT |
| `meld/losses.py` | Scale-invariant log loss |
| `scripts/` | Data preparation, feature caching (V-JEPA or DINOv2), training, evaluation, bootstrap intervals, analysis and figures |
| `scripts/paste_error.py` | Wrong-paste rates with predicted or true history depth and pose noise |
| `scripts/select_history.py` | Lit-frame bank history selection |
| `scripts/synthetic_shadows.py` | Synthetic ridge shadows for Shoemaker |
| `configs/` | Model configurations (`*_full.yaml` for the reported models) and `eval.yaml` for the evaluation windows and label tolerance |

| Notebook | Contents |
| --- | --- |
| `01_prepare_omnilrs` | Inspect the shards, check reprojection, write the 384×384 manifests |
| `02_train_base`, `03_train_memory` | First Base, MELD-K and MELD-G runs |
| `04_external_data` | Convert Shoemaker, POLAR Stereo and Chang'e-3, geometry checks |
| `05_phase1` | Training recipe and checkpoint selection at pilot scale |
| `06_phase2` | Dark-only MELD-G, MELD-G+D, hybrid and full-shuffle control |
| `07_phase3` | Ablations (history length and source, sun direction, pose noise, label tolerance, true-history bound) |
| `08_phase4` | Training on all 225 terrains, 3 seeds |
| `09_phase5` | Test evaluation on OmniLRS and the external sets, zero-shot baselines |
| `10_phase6` | Gain analysis, feature similarity, focal length, cost and qualitative figures |
| `11_followup_ablations` | Ablations, pasting error, lit-frame bank |
| `12_followup_transfer` | Synthetic shadows on Shoemaker, encoder comparison |

## Setup

```bash
git clone https://github.com/jgottlieb11/MELD.git
cd MELD
python -m pip install -e .
```

The notebooks were run on Colab. Upload a zip of the repository to `MyDrive/MELD/MELD_code.zip` and the first cell of each notebook unpacks it to `/content/MELD`. Data, features and checkpoints go under `data/` and `outputs/` and are copied to Drive. Neither folder is tracked.

Each memory model starts from the checkpoint of the model before it, so for one seed the order is

```bash
python scripts/train.py --config configs/base_full.yaml --seed 42
python scripts/train.py --config configs/meld_g_full.yaml --seed 42
python scripts/train.py --config configs/meld_gd_full.yaml --seed 42
python scripts/evaluate.py --checkpoint outputs/phase4/meld_gd_full/seed_42/best.pt \
    --manifest data/omnilrs_test/test.jsonl --memory normal --output scores.json
```

## References

- [V-JEPA 2.1](https://arxiv.org/abs/2603.14482) and [V-JEPA 2](https://arxiv.org/abs/2506.09985) ([code](https://github.com/facebookresearch/vjepa2))
- [OmniLRS](https://arxiv.org/abs/2309.08997) ([code](https://github.com/OmniLRS/OmniLRS))
- [LunarSim Shoemaker traverse](https://huggingface.co/datasets/elementrobotics/lunarsim-shoemaker-traverse-100m-v1)
- [NASA POLAR Stereo](https://ti.arc.nasa.gov/dataset/IRG_PolarDB/)
- [LuMon](https://openaccess.thecvf.com/content/CVPR2026W/AI4Space/html/Sekmen_LuMon_A_Comprehensive_Benchmark_and_Development_Suite_with_Novel_Datasets_CVPRW_2026_paper.html) and its [Chang'e-3 data](https://huggingface.co/datasets/LuMonDepth/ChangE-3)
- [Depth Anything V2](https://arxiv.org/abs/2406.09414), [MoGe-2](https://arxiv.org/abs/2507.02546), [VGGT](https://arxiv.org/abs/2503.11651)
- [Key-Value Memory Networks](https://arxiv.org/abs/1606.03126), [CUT3R](https://arxiv.org/abs/2501.12387), [Point3R](https://arxiv.org/abs/2507.02863), [VPD](https://arxiv.org/abs/2312.05359)
