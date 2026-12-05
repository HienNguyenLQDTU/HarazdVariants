"""Train and evaluate a fresh local S1-ref controlled-c P-A run."""
import argparse
import gc
import json
import multiprocessing as mp
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO = ROOT/'_deps'/'YOLOX'
WEIGHTS_URL = 'https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth'


def check_environment(reference):
    if sys.prefix == sys.base_prefix:
        raise RuntimeError('Use the Python interpreter in the .venv created by setup_env.py.')
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError('This environment requires Python 3.10. Follow the README to run setup_env.py.')
    if not REPO.is_dir():
        raise FileNotFoundError('YOLOX is missing. Run setup_env.py first.')
    commit = subprocess.check_output(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], text=True).strip()
    if commit != reference['yolox_commit']:
        raise RuntimeError(f'YOLOX commit mismatch: {commit}')
    sys.path.insert(0, str(REPO))
    import cv2
    import numba
    import numpy as np
    import torch
    import torchvision
    from yolox.data import COCODataset, MosaicDetection
    from paper1_s1_ref import FixedFogCOCO, worker_context

    cv2.setNumThreads(1)
    if not torch.cuda.is_available():
        raise RuntimeError('PyTorch cannot see a CUDA GPU. Check nvidia-smi and the selected CUDA wheel.')
    boxes = torch.tensor([[0., 0., 10., 10.]], device='cuda')
    torchvision.ops.nms(boxes, torch.ones(1, device='cuda'), 0.5)
    print('GPU:', torch.cuda.get_device_name(0), '| Torch:', torch.__version__,
          '| VRAM GiB:', round(torch.cuda.get_device_properties(0).total_memory/1024**3, 2),
          '| NumPy:', np.__version__, '| OpenCV:', cv2.__version__, '| Numba:', numba.__version__)
    print('YOLOX:', commit, '| DataLoader:', worker_context().get_start_method())
    return torch


def make_config(args, reference):
    data = args.data_root.expanduser().resolve()
    output = args.output_root.expanduser().resolve()
    if output == data or output.is_relative_to(data) or data.is_relative_to(output):
        raise ValueError('The output directory must be outside the dataset directory.')
    protected = {'paper1_draft_runs', 'paper1_draft_runs_c075_c050_theta0'}
    if any(part.casefold() in protected for part in output.parts):
        raise ValueError('Choose a new local output directory outside the previous Drive run roots.')
    archive = args.rtts_archive or data/'archives/RTTS/RTTS.zip'
    for relative in (*reference['source_hashes'], 'VOC/_SUCCESS.json',
                     'manifests/PA_haze_generation_jobs.csv', 'RTTS/_SUCCESS.json',
                     'protocols/PA/test_RTTS.json', 'RTTS/annotations/all.json'):
        if not (data/relative).is_file():
            raise FileNotFoundError(f'Missing P-A file in the local dataset: {data/relative}')
    marker = output/'local_run.json'
    identity = {'format': 's1-ref-pa-local-v1', 'data_root': str(data),
                'variant': reference['variant'], 'rtts_archive': str(archive.resolve())}
    if output.exists() and any(output.iterdir()):
        if not marker.is_file() or json.loads(marker.read_text(encoding='utf-8')) != identity:
            raise ValueError(f'The directory contains files from another run. Choose an empty directory: {output}')
    return dict(DATA_ROOT=str(data), OUTPUT_ROOT=str(output), LOCAL_ROOT=str(output/'cache_local'),
                PRETRAINED=str(output/'pretrained/yolox_s.pth'),
                RTTS_ARCHIVE=str(archive.resolve()), SEEDS=reference['seeds'],
                BATCH_SIZE=reference['batch'], NUM_WORKERS=reference['workers'],
                STOP_AFTER_EPOCH=args.stop_after_epoch, VAL_EVERY=reference['val_every'],
                SNAPSHOT_EVERY=reference['snapshot_every'], EVAL_BATCH_SIZE=reference['eval_batch_size'],
                COPY_WORKERS=4, CONF_THRESHOLD=reference['conf'], NMS_THRESHOLD=reference['nms'],
                MAX_PREDICTIONS_PER_IMAGE=reference['max_predictions'],
                FOG_DATA_SEED=reference['fog_seed'], OFFLINE_FOG_SEED=reference['fog_seed'],
                FOG_BUILD_WORKERS=2), marker, identity


def load_pretrained_file(ref, cfg, expected_sha):
    path = Path(cfg['PRETRAINED'])
    if path.is_file() and ref.sha256(path) == expected_sha:
        return
    target = Path(cfg['LOCAL_ROOT'])/'yolox_s.download.part'
    for attempt in range(3):
        try:
            request = urllib.request.Request(WEIGHTS_URL, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(request, timeout=90) as response, target.open('wb') as stream:
                from shutil import copyfileobj
                copyfileobj(response, stream, length=1024*1024)
            if ref.sha256(target) != expected_sha:
                raise RuntimeError('Downloaded YOLOX-S COCO weights failed SHA-256 verification.')
            ref.verified_copy(target, path)
            target.unlink()
            return
        except (OSError, RuntimeError):
            if attempt == 2:
                raise
            time.sleep(3 * (attempt + 1))


def smoke_test(ref, torch, cfg):
    from yolox.utils import ModelEMA

    seed = cfg['SEEDS'][0]
    ref.seed_all(seed)
    exp = ref.make_exp(cfg, seed)
    model = exp.get_model().cuda()
    ref.load_pretrained(model, cfg['PRETRAINED'])
    ema = ModelEMA(model, 0.9998)
    optimizer = exp.get_optimizer(cfg['BATCH_SIZE'])
    scaler = torch.amp.GradScaler('cuda', enabled=True)
    dataset = ref.build_train_dataset(exp)
    loader = ref.epoch_loader(dataset, cfg, seed, 0, False)
    iterator = iter(loader)
    try:
        imgs, targets, _, _ = next(iterator)
        imgs, targets = exp.preprocess(
            imgs.cuda(non_blocking=True).float(),
            targets.cuda(non_blocking=True).float(),
            (800, 800),  # Largest input size in the original multiscale schedule.
        )
        torch.cuda.reset_peak_memory_stats()
        optimizer.zero_grad(set_to_none=True)
        with torch.autograd.graph.save_on_cpu(), torch.autocast(device_type='cuda', dtype=torch.float16):
            loss = model(imgs, targets)['total_loss']
        if not torch.isfinite(loss):
            raise RuntimeError('Smoke test: non-finite loss.')
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        ema.update(model)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()/1024**3
        print(f'Smoke test OK: {tuple(imgs.shape)} · peak allocated {peak:.2f} GiB')
    finally:
        del iterator, loader


def evaluate(ref, cfg, report_root):
    results = {}
    output = Path(cfg['OUTPUT_ROOT'])
    completed = [seed for seed in cfg['SEEDS'] if (
        output/f'PA_{ref.OFFLINE_VARIANT}_seed{seed}'/'checkpoints'/'final_epoch_080.pth'
    ).is_file()]
    if not completed:
        print('No epoch-80 EMA checkpoint is available for evaluation.')
        return results
    local = Path(cfg['LOCAL_ROOT'])
    rtts_view, audit = ref.prepare_rtts_test(cfg)
    annotation = local/'annotations/rtts_test.json'
    ref.write_json(annotation, rtts_view)
    ref.write_json(report_root/'RTTS_path_repair.json', audit)
    for seed in completed:
        result = ref.evaluate_final(cfg, seed, annotation)
        if result is not None:
            results[seed] = {'VOC': result['VOC_clean'], 'RTTS': result['RTTS']}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, help='Local paper1_draft_dataset directory.')
    parser.add_argument('--output-root', type=Path, default=ROOT/'S1_Ref_PA_Local_Run')
    parser.add_argument('--rtts-archive', type=Path, help='Path to RTTS.zip if it is outside the default location.')
    parser.add_argument('--stop-after-epoch', type=int, choices=range(1, 81), metavar='1–80')
    parser.add_argument('--check-env', action='store_true')
    args = parser.parse_args()
    if not args.check_env and args.data_root is None:
        parser.error('Training requires --data-root.')
    reference_path = ROOT/'reference_run.json'
    if not reference_path.is_file():
        parser.error('Copy reference_run.json from the original S1_Ref_PA_Local.zip into this directory.')
    reference = json.loads(reference_path.read_text(encoding='utf-8'))
    torch = check_environment(reference)
    if args.check_env:
        return

    import paper1_s1_ref as ref
    from report import export_report
    cfg, marker, identity = make_config(args, reference)
    if not marker.exists():
        ref.write_json(marker, identity)
    Path(cfg['LOCAL_ROOT']).mkdir(parents=True, exist_ok=True)
    local_hashes = {p: ref.sha256(Path(cfg['DATA_ROOT'])/p) for p in reference['source_hashes']}
    differs = [p for p, value in local_hashes.items() if value != reference['source_hashes'][p]]
    ref.write_json(Path(cfg['OUTPUT_ROOT'])/'source_comparison.json', {
        'reference': reference['source'], 'reference_file': reference['file'],
        'reference_hashes': reference['source_hashes'], 'local_hashes': local_hashes,
        'different_sha256': differs,
    })
    if differs:
        print('Local JSON SHA-256 differs from the reference Colab run:', ', '.join(differs))
        print('File formatting or contents may differ. The runner checks the P-A image and label counts.')
    ref.prepare_train(cfg)
    load_pretrained_file(ref, cfg, reference['pretrained_sha256'])
    cfg['FOG_PLAN'] = ref.prepare_ref_fog(cfg)
    cfg['OFFLINE_ASSETS'] = ref.prepare_offline_assets(cfg)
    try:
        smoke_test(ref, torch, cfg)
    except torch.cuda.OutOfMemoryError as error:
        raise RuntimeError(
            'Insufficient GPU memory for the batch-16 smoke test at 800×800. '
            'Close other GPU applications and retry with the same settings.'
        ) from error
    gc.collect()
    torch.cuda.empty_cache()
    for seed in cfg['SEEDS']:
        print(f'===== PA_{ref.OFFLINE_VARIANT}_seed{seed} =====')
        ref.run_seed(cfg, seed)
    report_root = Path(cfg['OUTPUT_ROOT'])/'S1_Ref_Controlled_C_PA_Evaluation'
    export_report(evaluate(ref, cfg, report_root), report_root, ref.CLASS_NAMES)


if __name__ == '__main__':
    mp.freeze_support()
    main()
