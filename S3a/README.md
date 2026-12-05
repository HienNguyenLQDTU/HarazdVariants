# S3a – Fourier style transfer from real haze (FDA)

Fourier Domain Adaptation: the low-frequency amplitude of a real hazy image (URHI) is blended into the clean VOC image, keeping the phase of the VOC image. No depth map is used.

```
amp_new = (1 − λ) · amp_VOC + λ · amp_URHI   inside the low-frequency square around the spectrum centre
                                             (half side = r · min(height, width)); phase = phase_VOC
```

| Level | λ | r | Target contrast ratio c (P10–P90 of S1 on 200 calibration images) |
|---|---|---|---|
| Light | 0.25–0.5 | 0.01–0.03 | 0.704–0.971 |
| Dense | 0.5–0.9 | 0.01–0.03 | 0.594–0.947 |

λ and r are sampled uniformly per image; the ranges were chosen with `--sweep` on the 200 calibration images.
c = std(L_hazy) / std(L_clean), L = 0.299R + 0.587G + 0.114B, measured on the saved image.
If c falls outside the target range, another style image and new λ, r are drawn, up to 5 attempts; the attempt closest to the range is kept and the result is logged in the manifest.
All random choices are seeded from the image id (seed 2026), so a re-run reproduces the images byte for byte.

## Installation
```
pip install numpy opencv-python pillow imagehash
```
Tested with Python 3.10, numpy 2.0, OpenCV 5.0, Pillow 11.3, ImageHash 4.3.

## Data
Everything is read from `dataset/` next to the scripts (or from the folder in the `HARAZD_DATA` environment variable):
- `dataset/VOC/` – VOC (5 classes, RTTS5 taxonomy), download from https://drive.google.com/drive/folders/1wYX85vxswl71ZzB0Za2MBXJOwBMqyGiF
- `dataset/URHI/` – URHI real hazy images (RESIDE), used as style images
- `dataset/protocols/PA/` – `train_clean.json`, `val_clean.json`, `calibration_train_200.json`, `test_RTTS.json`
- `dataset/protocols/URHI/style_and_fid_reference.json`

`S3a_style_pool.json` (in this folder) lists the 3,967 URHI images used as styles: 842 of the 4,809 URHI images were dropped because they are near-duplicates of RTTS test images (pHash, Hamming distance ≤ 4). It is rebuilt by `build_style_pool.py`.

## Generating images
```
python generate_s3a.py --sweep                  # optional: c for a grid of λ, r on the 200 calibration images
python generate_s3a.py --calibration            # optional: 200 calibration images -> dataset/S3a_calibration/
python generate_s3a.py --splits train val       # all images -> dataset/S3a/
```
Output: `dataset/S3a/{light,dense}/<split>/*.jpg` (JPEG quality 95) plus `dataset/S3a/manifest.csv` (style image, λ, r, c, attempts per image).
File names and sub-folders mirror `dataset/VOC/images/`, so the original annotations can be reused.

Measured run time of `generate_s3a.py --splits train val` (10,845 images × 2 levels, CPU, single process): about 65 min (train 2,888 s, val 1,001 s).

## Files
- `generate_s3a.py` – generates the two haze levels and the manifest
- `build_style_pool.py` – builds `S3a_style_pool.json`, excluding URHI images that duplicate RTTS
- `S3a_style_pool.json` – the style-image list used for the images in the paper
- `settings.json` – the settings used for the images in the paper
