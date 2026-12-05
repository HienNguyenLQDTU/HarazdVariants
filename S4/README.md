# S4 – Haze generation for VOC with HazeGen

Based on HazeGen (CVPR 2025, "Learning Hazing to Dehazing"): https://github.com/ruiyi-w/Learning-Hazing-to-Dehazing – https://arxiv.org/abs/2503.19262
The authors' original README: `HazeGen/README_upstream.md`.

## Installation
```
python -m venv .venv
.venv/bin/pip install -r HazeGen/requirements.txt
```
Tested on an RTX 3060 Ti 8 GB, Python 3.10, fp16 (fp32 does not fit in 8 GB).

## Data and weights
- `data/VOC/` – VOC (5 RTTS5 classes), download from https://drive.google.com/drive/folders/1wYX85vxswl71ZzB0Za2MBXJOwBMqyGiF
  (clean images in `data/VOC/images/<split>/`)
- `HazeGen/weights/v2-1_512-ema-pruned.ckpt` – Stable Diffusion 2.1 base: https://huggingface.co/stabilityai/stable-diffusion-2-1-base
- `HazeGen/weights/stage1.pt` – HazeGen IRControlNet: https://pan.baidu.com/s/1vbxEwftJC9nUaMXJ-t9sww?pwd=8egg

Directory layout at run time (the scripts locate the S4 root themselves):
```
S4/
  HazeGen/   code (modified) + weights/
  scripts/   run scripts
  data/VOC/  dataset
  .venv/
```

## Generating images
```
sh scripts/gen_dense_light.sh
```
Generates 2 haze levels for the 10,845 images listed in `HazeGen/image_list_10845.txt` (VOC images with at least one non-difficult box of the 5 RTTS classes):

| Level | `--w` (cfg_scale) | Output folder |
|---|---|---|
| Dense | 0.7 | `dense_VOC_haze/<split>/*.png` |
| Light | 1.4 | `ligth_VOC_haze/<split>/*.png` (folder name kept as originally used) |

Common settings: HazeGen stage 1, 50 sampling steps, fp16, prompt `"hazy, foggy, misty, obscure, smoggy."`.
A smaller `w` gives denser haze (chosen after trying `w` = 0.5 / 0.7 / 1.1 / 1.4 on 6 images, see `scripts/try2.sh`, `scripts/try_variants.sh`).
File names and subfolders mirror `data/VOC/images/` (with a `.png` extension), so the original annotations can be reused.
The script is resumable (images already generated are skipped); failed images are logged to `<output folder>.failed.txt`.

Note: there is no fixed seed (HazeGen uses the sampler's random noise), so a re-run will not reproduce the images pixel for pixel.

## Changes from the original code
`HazeGen/run_batch_v2.py` (batch generation script added by us; the model code in `diffbir/` is unchanged):
- reads the image list from `--list`, keeps the subfolder structure, supports sharding with `--shard/--num_shards`
- `--fp16` (half-precision weights + autocast), `--w` to change cfg_scale, `--prompt`, `--steps`
- images with a side < 512 are upscaled, with the long side capped at 1024 to avoid OOM on 8 GB; results are resized back to the original size
- atomic writes (tmp file then rename), 3 retries on OOM, skips images that already exist

`HazeGen/run_batch.py` is the first version (no `--w`, `--prompt`), used by `scripts/run_full.sh` to generate the default `w=0.85` version → `out/hazegen_raw`.

## Files
- `scripts/gen_dense_light.sh` – generates the dense/light levels (the version used for S4)
- `scripts/run_full.sh` – supervisor that keeps running `run_batch.py` until all images exist (cron + flock), default `w=0.85`
- `scripts/verify.py` – counts missing outputs; `--deep` also checks each output decodes and matches the source size, deleting bad ones
- `scripts/haze_stats.py` – haze statistics (DCP transmission, saturation, contrast, …) of source vs generated images → `haze_stats.csv`
- `scripts/try2.sh`, `scripts/try_variants.sh` – try `w` / prompt values on `HazeGen/list_try6.txt`
- `HazeGen/` – HazeGen code (the authors' Apache-2.0 license, see `HazeGen/LICENSE`)
