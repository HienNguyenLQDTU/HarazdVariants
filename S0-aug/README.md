# S0-aug with S1-calibrated RandomFog

S0-aug uses Albumentations RandomFog to generate offline training images. It calibrates RandomFog against S1's contrast measurements and targets light fog at `c = 0.70–0.80` and dense fog at `c = 0.45–0.55`. YOLOX-S uses a hybrid sampler with one-third clean and two-thirds foggy image reads. The experiment runs for 80 epochs per seed using seeds 0, 1, and 2.

## Train

Open [S0-aug.ipynb](S0-aug.ipynb) in Google Colab with a GPU. Set `DATA_ROOT` to the normalized P-A dataset. Set `S1_CALIBRATION_DIR` to the directory containing S1's `calibration_c.csv` and `calibration_summary.json`. By default this is `S1_inputs/` inside `paper1_draft_runs_c075_c050_theta0`. The [S1 notebook](../S1/S1.ipynb) produces those files. `BASE_RUNS_ROOT` points to the baseline run directory.

Run the notebook in order to calibrate RandomFog, prepare training PNGs, and train the detector. Calibration, manifests and fog assets are saved in `S0-aug-calibrated-offline_inputs/`. Detector checkpoints are saved under `PA_S0-aug-calibrated-offline_seed<seed>/`.

## Evaluate

Open [S0-aug-evaluation.ipynb](S0-aug-evaluation.ipynb) and set `DATA_ROOT` and `RUNS_ROOT` to the dataset and training output directories. The evaluator uses epoch-80 checkpoints and original images from the clean VOC 2007 and RTTS splits. If needed, set `RTTS_ARCHIVE` to the original archive for RTTS path repair.

DOCX and CSV tables are saved under `S0_Aug_PA_Evaluation/`. The S0 comparison is included when all three seeds have been evaluated.
