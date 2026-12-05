# S3b – Fog generation for VOC with PHATNet

Based on PHATNet (ICCV 2025): https://github.com/pp00704831/PHATNet – https://arxiv.org/abs/2507.14826

## Installation
```
pip install torch torchvision opencv-python numpy thop
```

## Required data (place under `dataset/`)
- `dataset/VOC/` – VOC (5 classes, RTTS5 taxonomy), download from https://drive.google.com/drive/folders/1wYX85vxswl71ZzB0Za2MBXJOwBMqyGiF
- `dataset/PHATNet_NHHaze20.pth` – PHATNet weights, download from https://drive.google.com/drive/folders/15FCWSjL79uNeM5lieVMcwEvGj7AIbzVd
- `dataset/NHHaze21/haze/` – real hazy images used as fog-pattern references, download from https://drive.google.com/drive/folders/16ykFSBYFrEfssnVxVgz-yyI4iD8cT513

## Generating images
```
python PHATNet/gen_fog_voc.py --lists dataset/protocols/PA/train_clean.json dataset/protocols/PA/val_clean.json
```
- Level 1 (Light Fog): mean transmission 0.75 ± 0.05 → `dataset/VOC/image_Level_1_Light_Fog/<split>/`
- Level 2 (Dense Fog): mean transmission 0.50 ± 0.05 → `dataset/VOC/image_Level_3_Dense_Fog/<split>/`
- Per-image statistics: `dataset/VOC/fog_levels.csv`

File names and sub-folders mirror `dataset/VOC/images/`, so the original annotations can be reused.
The script is resumable: images whose two outputs already exist are skipped.

## Files
- `PHATNet/gen_fog_voc.py` – generates the two fog levels for VOC
- `PHATNet/cal_fog_levels.py` – recomputes/checks the fog level of generated images
- `PHATNet/test_haze_transfer.py` – shared helpers (DCP transmission, image I/O)
- `PHATNet/model/PHATNet.py` – network architecture
- `luuy.md` – detailed notes on the VOC dataset and generation results (Vietnamese)
