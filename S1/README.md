# S1 with Metric3D depth

S1 uses Metric3D v2 ViT-Small depth and the atmospheric scattering model to generate fog. The contrast bands are `c = 0.70–0.80` for light fog and `c = 0.45–0.55` for dense fog. YOLOX-S uses a hybrid sampler with one-third clean and two-thirds foggy image reads. The experiment runs for 80 epochs per seed using seeds 0, 1, and 2.

## Train

Open [S1.ipynb](S1.ipynb) in Google Colab with a GPU. Set `DATA_ROOT` to the normalized P-A dataset. The default `EXPERIMENT_ROOT` is `paper1_draft_runs_c075_c050_theta0` in My Drive. Run the notebook in order to prepare Metric3D, generate the calibration set and fog images, and train the detector. The calibration files `S1_inputs/calibration_c.csv` and `S1_inputs/calibration_summary.json` are inputs to [S0-aug](../S0-aug/README.md). Detector checkpoints are saved under `PA_S1_seed<seed>/`.

## Evaluate

Open [S1-evaluation.ipynb](S1-evaluation.ipynb) with the matching `DATA_ROOT` and `RUNS_ROOT`. The evaluator uses verified epoch-80 EMA checkpoints and runs on 2,734 clean VOC 2007 images and 4,322 RTTS images. This evaluation requires the checkpoints and the original evaluation images.

DOCX and CSV tables are written under `S1_PA_Evaluation/`. The S0 comparison is included when all three seeds have been evaluated.
