# S0 clean baseline

S0 trains YOLOX-S on 8,111 clean VOC images from the five-class P-A training split. The notebook starts from the official COCO weights and trains for 80 epochs per seed using seeds 0, 1, and 2.

## Train

Open [S0.ipynb](S0.ipynb) in Google Colab with a GPU. Mount Google Drive and set `DATA_ROOT` to the normalized `paper1_draft_dataset`, including its `protocols/PA/` annotation files. The default `OUTPUT_ROOT` is `paper1_draft_runs` in My Drive. Run the cells in order. Each seed stores its configuration and checkpoints in `PA_S0_seed<seed>/`. Rerunning with the same settings resumes from the latest valid checkpoint.

## Evaluate

Open [S0-evaluation.ipynb](S0-evaluation.ipynb) with the same dataset and run roots. It reads the saved epoch-80 checkpoints and their JSON receipts, then evaluates on 2,734 clean VOC 2007 images and 4,322 RTTS images. If RTTS paths collide, set `RTTS_ARCHIVE` to the original `RTTS.zip` so the evaluator can recover the image–XML pairs.

Per-seed metrics and predictions are saved in each run's `evaluation/` directory. The combined tables are `S0_results_per_seed.csv` and `S0_results_mean_std.csv` in `OUTPUT_ROOT`.
