# S1-ref with controlled contrast

S1-ref uses IA-YOLO pseudo-depth and selects the scattering coefficient for each image and fog level to meet its contrast target. The light band is `c = 0.70–0.80` and the dense band is `c = 0.45–0.55`. YOLOX-S uses a hybrid sampler with one-third clean and two-thirds foggy image reads. The experiment runs for 80 epochs per seed using seeds 0, 1, and 2.

## Train in Colab

Open [S1-ref.ipynb](S1-ref.ipynb) in Google Colab with a GPU. Set `DATA_ROOT` to the normalized P-A dataset, `BASE_RUNS_ROOT` to the baseline results directory, and `OUTPUT_ROOT` to the controlled-contrast runs directory. Run the cells in order to generate offline fog images and train YOLOX-S. Fog recipes and assets are stored under `S1-ref-controlled-c_inputs/`. Checkpoints are saved under `PA_S1-ref-controlled-c_seed<seed>/`. With the notebook default `FRESH_RUN_SEEDS = [2]`, the seed 2 directory ends in `_fresh`.

## Evaluate

Open [S1-ref-evaluation.ipynb](S1-ref-evaluation.ipynb) with the same dataset and output paths, and match `FRESH_RUN_SEEDS` to the training run directories. The evaluator uses verified epoch-80 EMA checkpoints and scores clean VOC, the fixed foggy VOC evaluation split, and RTTS. The report tables summarize clean VOC and RTTS. DOCX and CSV files are written under `S1_Ref_Controlled_C_PA_Evaluation/`.

## Run locally

See the [local setup guide](local/README.md) and [local notebook](local/S1-ref-local.ipynb) for Python 3.10, virtual environment setup, GPU settings, and the local reference file required by the runner.
