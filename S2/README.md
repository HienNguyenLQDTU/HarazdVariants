# S2 – Non-homogeneous physics-based haze for VOC

Atmospheric scattering model with metric depth, a spatially varying density map, tinted airlight and sensor degradation:

```
I = J·t + A·(1 − t),   t = exp(−β · m(x) · d(x))
```

- `d(x)` – metric depth in metres from Metric3D v2 ViT-Small (horizontal FOV assumed 60°, clamped to 0–300 m), same settings as S1
- `m(x)` – MCBM density map (Markov chain + Brownian motion, after HazeFlow), resized to the image, divided by its mean, randomly flipped
- `β` – sampled as in S1: truncated normal (mean 0.045, std 0.02) within the level range
- `A` – airlight as in S1 (truncated normal 0.8 ± 0.05 in [0.7, 0.9]) plus a per-channel tint, uniform in [−0.05, 0.05]
- Degradation, each applied with probability 0.5: Gaussian blur σ ∈ [0.3, 1.5], Gaussian noise σ ∈ [0.005, 0.02], JPEG quality ∈ [40, 90]

| Level | β range | Target contrast ratio c (P10–P90 of S1 on 200 calibration images) |
|---|---|---|
| Light | 0.020–0.045 | 0.704–0.971 |
| Dense | 0.045–0.160 | 0.594–0.947 |

c = std(L_hazy) / std(L_clean), L = 0.299R + 0.587G + 0.114B, measured on the saved image.
If c falls outside the target range, β is resampled, up to 5 attempts; the attempt closest to the range is kept and the result is logged in the manifest.
All random choices are seeded from the image id (seed 2026), so a re-run reproduces the images byte for byte.

## Installation
```
pip install numpy opencv-python scipy torch
```
Tested with Python 3.10, numpy 2.0, OpenCV 5.0, SciPy 1.15, PyTorch 2.5.1 (CUDA 12.1), RTX 3070.

## Data and weights
Everything is read from `dataset/` next to the scripts (or from the folder in the `HARAZD_DATA` environment variable):
- `dataset/VOC/` – VOC (5 classes, RTTS5 taxonomy), download from https://drive.google.com/drive/folders/1wYX85vxswl71ZzB0Za2MBXJOwBMqyGiF
- `dataset/protocols/PA/` – `train_clean.json`, `val_clean.json`, `calibration_train_200.json`
- `dataset/_model/metric_depth_vit_small_800k.pth` – Metric3D v2 weights: https://huggingface.co/JUGGHM/Metric3D
- `third_party/Metric3D/` – Metric3D code (https://github.com/YvanYin/Metric3D, commit `eb5b6fac0dc155e4e52f576e304fbf11655ff339`), or set `METRIC3D_REPO`

## Generating images
```
python make_mcbm.py 1000                  # 1,000 MCBM density maps -> dataset/MCBM/ (CPU)
python compute_depth.py --splits train val  # metric depth -> dataset/VOC_depth_m/<id>.npy (GPU)
python generate_s2.py --calibration       # optional: 200 calibration images -> dataset/S2_calibration/
python generate_s2.py --splits train val  # all images -> dataset/S2/
```
Output: `dataset/S2/{light,dense}/<split>/*.jpg` (JPEG quality 95) plus `dataset/S2/manifest.csv` (β, V = 3.912/β, A, MCBM id, degradation, c, attempts per image).
File names and sub-folders mirror `dataset/VOC/images/`, so the original annotations can be reused.
`compute_depth.py --verify` compares the depth maps with the 200 maps from the S1 notebook.

Measured run time of `generate_s2.py --splits train val` (10,845 images × 2 levels, CPU, single process): about 12 min (train 557 s, val 166 s), not counting the depth and MCBM steps.

## Files
- `generate_s2.py` – generates the two haze levels and the manifest
- `compute_depth.py` – Metric3D v2 metric depth, same function as the S1 notebook
- `make_mcbm.py` – MCBM density maps, algorithm of cloor/HazeFlow `brownian_motion_generation.py` with every random choice seeded by the map index
- `settings.json` – the settings used for the images in the paper
