# S1-ref local training

This is the local runner for the P-A controlled-contrast S1-ref experiment. It starts seeds 0, 1, and 2 from epoch 1 in a new output directory. It uses the settings and input checksums recorded in `reference_run.json` from `paper1_draft_runs_c075_c050_theta0`. Training reads the local dataset and writes checkpoints, metrics, and reports to the local output directory.

## Setup

Copy `reference_run.json` from the original `S1_Ref_PA_Local.zip` into this directory. This local file supplies the reference settings and checksums, and Git ignores it.

Install 64-bit Python 3.10, Git, and an NVIDIA driver compatible with PyTorch CUDA. From this directory, create the virtual environment and check the GPU:

```powershell
py -3.10 setup_env.py
```

On Linux, use `python3.10 setup_env.py`. The default installs PyTorch 2.8.0 and torchvision 0.23.0 with the CUDA 12.8 wheels. The setup script also accepts `--cuda cu126` and `--cuda cu129`. Setup requires internet access for Python packages and the pinned YOLOX repository. A first run also fetches the official YOLOX-S COCO initialization weights and the checksummed IA-YOLO fog renderer.

## Train and evaluate

Use the normalized `paper1_draft_dataset`, including the P-A protocol JSON files, VOC and RTTS annotations, and `manifests/PA_haze_generation_jobs.csv`. Update both example paths:

```powershell
.\.venv\Scripts\python.exe run_local.py --data-root "D:\data\paper1_draft_dataset" --output-root "D:\experiments\S1_Ref_PA_Local_Run"
```

On Linux, use `./.venv/bin/python run_local.py --data-root /path/to/paper1_draft_dataset --output-root /path/to/new_run`. For Jupyter, open `S1-ref-local.ipynb` in this directory and set `DATA_ROOT` and `OUTPUT_ROOT`. It launches the same runner in a separate process so Windows can use both DataLoader workers.

Rerun the same command with the same checkout and output path to resume a run created by this release. Use the original local package to resume a run created with that package, since the published runner has a different source fingerprint. Set `--rtts-archive /path/to/RTTS.zip` if the original archive is outside `archives/RTTS/RTTS.zip` in the dataset.

## GPU memory

The runner uses the recorded settings: batch size 16 for training, batch size 8 for evaluation, two workers, 80 epochs per seed, base size 640, and multiscale sizes 480–800. It offloads tensors saved for backward to system RAM. The smoke test runs forward, backward, optimizer, and EMA updates at batch size 16 and 800×800 before training. An out-of-memory error stops the run with these settings intact.

## Outputs

- `S1-ref-controlled-c_inputs/` contains the pinned fog renderer, manifests, contrast statistics, and fog-image shards.
- `PA_S1-ref-controlled-c_seed*/` contains checkpoints, histories, validation scores, metrics, and predictions.
- `S1_Ref_Controlled_C_PA_Evaluation/all_seeds/` contains the DOCX report in the S0 table format and the corresponding CSV files.
- `source_comparison.json` records the local and reference input hashes.
