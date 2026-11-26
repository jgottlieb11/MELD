# MELD

**Memory-Enhanced Lunar Depth Estimation**

MELD tests whether memory of earlier frames improves metric monocular depth for a lunar rover when the current frame is shadowed. Low sun angles on the Moon leave large, nearly black shadows that a single image cannot resolve, but the same ground may have been seen lit from an earlier position or under a different sun. We compare a single-frame model against two memory models on held-out OmniLRS terrains and split the shadow error by whether the ground was seen lit in the history.

Advanced AI course project by Justin Gottlieb, Md Siddique and Victor Yang.

## Models

All models share a frozen V-JEPA 2.1 encoder (`apiantonio/vjepa2.1-vit-base-384`, 24×24 tokens) and the same convolutional depth head with a Softplus output in metres. Only the memory differs.

| Model | Memory | Trainable parameters |
| --- | --- | ---: |
| **Base** | None, current frame only | 2.65M |
| **MELD-K** | Learned query/key/value retrieval over the tokens of 8 history frames, top-5, gated residual fusion | 1.57M |
| **MELD-G** | History tokens lifted to 3D with Base-predicted depth, intrinsics and camera-to-world poses, projected into the current view; lit points only, gated fusion | 1.77M |
| **Swap-in** | No training. Dark current pixels replaced by Base depth reprojected from lit history pixels | 0 |

MELD-K and MELD-G start from the Base checkpoint of the same seed with the head frozen and a zero-initialised memory branch, so with memory off they reproduce Base exactly. MELD-G is inspired by the 3D particle representation of VPD; it is not an implementation of VPD's learned simulator.

## Data

[OmniLRS](https://github.com/OmniLRS/OmniLRS) export: 51 shards, 255 terrains, 510 drives, 100,578 frames of 512×512 RGB, uint16 mm depth, shadow masks, camera-to-world poses and intrinsics. Each terrain has two drives under different sun positions.

| Split | Terrains | Frames | Windows |
| --- | ---: | ---: | ---: |
| Base train | 8 | 3,142 | 2,932 |
| Memory train | 48 | 15,849 | 3,222 cross-light |
| Validation | 10 | 3,931 | 3,707 (845 cross-light) |

A window is 8 history frames plus the current frame. For the memory models the history comes from the other drive of the same terrain (within 2 m and 30°, sun changed by at least 5°), since the sun barely moves within a drive.

## Pipeline

The notebooks run on Colab and call the modules in `meld/` and `scripts/`.

| Notebook | Steps |
| --- | --- |
| `01_prepare_omnilrs.ipynb` | Inspect the shards, check reprojection, write the 384×384 train/val manifests |
| `02_train_base.ipynb` | Cache V-JEPA features, train Base (3 seeds), evaluate, trivial baselines |
| `03_train_memory.ipynb` | Build the 48-terrain memory split, train MELD-K and MELD-G (3 seeds), evaluate all models with memory normal / shuffled / off, tables and figures |

| Path | Contents |
| --- | --- |
| `meld/omnilrs.py` | OmniLRS reader |
| `meld/data.py` | Manifest validation, windows, cross-light history selection |
| `meld/features.py` | Frozen V-JEPA encoder |
| `meld/geometry.py` | Projection, reprojection, z-buffer |
| `meld/models/` | Base, MELD-K, MELD-G, Swap-in |
| `meld/visibility.py` | Seen-before / never-seen labels (evaluation only) |
| `meld/losses.py` | SiLog loss |
| `scripts/` | Data preparation, feature extraction, training, evaluation, checks, comparison tables and figures |
| `configs/` | Base, MELD-K and MELD-G configurations used for the results below |

### Setup

```bash
git clone https://github.com/jgottlieb11/MELD.git
cd MELD
python -m pip install -e .
```

On Colab, upload a zip of the repository to `MyDrive/MELD/` as `MELD_code.zip`; the first cell of each notebook unpacks it to `/content/MELD`. Data and checkpoints are written under `data/` and `outputs/` and copied to Drive; neither is tracked in git.

## Evaluation

Metrics are AbsRel, RMSE and δ1 on all valid pixels, shadow pixels and lit pixels. Shadow pixels are further split into **seen-before** (the surface projects to a lit history pixel at the same true depth, within 5%) and **never-seen**. The labels use true depth, poses and shadow masks and are never model inputs. Shuffled memory takes history from another terrain; memory off drops the history.

## Results (Milestone 3)

845 held-out cross-light validation windows, mean ± std over 3 seeds.

| Model | Memory | AbsRel | RMSE (m) | Shadow AbsRel | vs Base |
| --- | --- | ---: | ---: | ---: | ---: |
| Base | – | 0.1389 ± 0.0034 | 0.715 | 0.1729 ± 0.0049 | – |
| Swap-in | normal | 0.1319 ± 0.0043 | 0.701 | 0.1555 ± 0.0019 | −10.1% |
| MELD-K | normal | 0.1346 ± 0.0105 | 0.712 | 0.1611 ± 0.0129 | −6.8% |
| MELD-K | shuffled | 0.1594 ± 0.0130 | 0.805 | 0.1949 ± 0.0211 | +12.8% |
| MELD-G | normal | 0.1282 ± 0.0055 | 0.692 | 0.1577 ± 0.0064 | −8.8% |
| MELD-G | shuffled | 0.1480 ± 0.0083 | 0.759 | 0.1755 ± 0.0092 | +1.5% |

Memory off matches Base exactly for both memory models. 26.3% of shadow pixels are seen-before.

| Model | Lit AbsRel | Seen-before AbsRel | Never-seen AbsRel |
| --- | ---: | ---: | ---: |
| Base | 0.1144 | 0.1882 | 0.1674 |
| Swap-in | 0.1148 (+0.3%) | 0.1125 (−40.2%) | 0.1708 (+2.0%) |
| MELD-K | 0.1154 (+0.9%) | 0.1604 (−14.8%) | 0.1614 (−3.6%) |
| MELD-G | 0.1068 (−6.6%) | 0.1520 (−19.2%) | 0.1597 (−4.6%) |

MELD-G's gain is about four times larger on seen-before than on never-seen shadow, and shuffling its history removes it. MELD-K is hurt about equally on both groups by shuffling, so it uses history as scene context rather than recovering specific terrain.

**Limitations.** OmniLRS only; no external test set yet. Short 2k-step budget, and the selected memory checkpoints are early (MELD-K at step 0–200). The 5% label tolerance has not been varied. Only 23% of validation windows have cross-light history.

## Next steps

- Longer memory training and checkpoint selection on shadow error.
- Lighting-augmented single-frame baseline and zero-shot baselines (Depth Anything V2, MoGe-2, VGGT).
- Reserved OmniLRS test split; transfer to Shoemaker and POLAR Traverse.
- Sensitivity of the seen-before labels to the depth tolerance.

## Research references

These are the primary papers, official implementations, and dataset sources used in developing the proposal. They establish context and inspiration; they do not imply the cited architectures were reproduced in this repository.

### Visual representations and depth estimation

- [V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning (2026)](https://arxiv.org/abs/2603.14482) — proposed frozen dense visual backbone.
- [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning (2025)](https://arxiv.org/abs/2506.09985) — world-model and video-representation lineage; [official implementation](https://github.com/facebookresearch/vjepa2).
- [Depth Anything V2 (NeurIPS 2024)](https://arxiv.org/abs/2406.09414) — strong framewise depth-estimation reference; [official code](https://github.com/DepthAnything/Depth-Anything-V2).
- [Video Depth Anything: Consistent Depth Estimation for Super-Long Videos (CVPR 2025)](https://arxiv.org/abs/2501.12375) — temporal depth consistency reference; [project](https://videodepthanything.github.io/).
- [LuMon: A Comprehensive Benchmark and Development Suite with Novel Datasets for Lunar Monocular Depth Estimation (CVPR 2026 AI4Space Workshop)](https://openaccess.thecvf.com/content/CVPR2026W/AI4Space/html/Sekmen_LuMon_A_Comprehensive_Benchmark_and_Development_Suite_with_Novel_Datasets_CVPRW_2026_paper.html) — lunar-domain baselines, datasets, and the motivation for lunar-specific evaluation; [code](https://github.com/MetuLuMon/LuMon-depth).

### Temporal memory and geometric scene representations

- [Attention Is All You Need (NeurIPS 2017)](https://arxiv.org/abs/1706.03762) — attention-based content retrieval.
- [Key-Value Memory Networks (EMNLP 2016)](https://arxiv.org/abs/1606.03126) — stored keys and values as a retrieval mechanism.
- [Continuous 3D Perception Model with Persistent State (CUT3R, CVPR 2025)](https://arxiv.org/abs/2501.12387) — continuous 3D perception with state across frames; [code](https://github.com/CUT3R/CUT3R).
- [Point3R: Streaming 3D Reconstruction with Explicit Spatial Pointer Memory (2025)](https://arxiv.org/abs/2507.02863) — explicit spatial-pointer memory; an earlier candidate for MELD-P.
- [Learning 3D Particle-based Simulators from RGB-D Videos (VPD, 2023)](https://arxiv.org/abs/2312.05359) — motivation for 3D particle/spatial representations. MELD-G is **inspired by** this geometric perspective; it is not an implementation of VPD's learned physical simulator.

### Lunar simulation and physical analogs

- [OmniLRS: A Photorealistic Simulator for Lunar Robotics (ICRA 2024)](https://arxiv.org/abs/2309.08997) — [simulator code](https://github.com/OmniLRS/OmniLRS).
- [LuSNAR: A Lunar Segmentation, Navigation and Reconstruction Dataset Based on Multisensor for Autonomous Exploration](https://arxiv.org/abs/2407.06512) — [dataset code and download instructions](https://github.com/zqyu9/LuSNAR-dataset).
- [The POLAR Traverse Dataset: Stereo Camera Images Simulating Traverses across Lunar Polar Terrain under Extreme Lighting Conditions](https://arxiv.org/abs/2403.12194) — [NASA dataset](https://ti.arc.nasa.gov/dataset/PolarTrav).
- [NASA POLAR Stereo Dataset](https://ti.arc.nasa.gov/dataset/IRG_PolarDB/) — physical terrain, stereo, and LiDAR geometry references.
- [LunarSim Shoemaker Traverse](https://huggingface.co/datasets/elementrobotics/lunarsim-shoemaker-traverse-100m-v1) — intended final synthetic temporal evaluation.
- [LuMon LunarSim](https://huggingface.co/datasets/LuMonDepth/LunarSim) and [LuMon Chang'e-3](https://huggingface.co/datasets/LuMonDepth/ChangE-3) — supplementary simulation and real-lunar validation data.

