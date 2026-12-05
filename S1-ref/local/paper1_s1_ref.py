"""Paper 1 S1-ref: official IA-YOLO VOC-Foggy on VOC -> RTTS, using the pinned official YOLOX-S modules.

Source data are read only. This module deliberately has no download-dataset path.
"""
import contextlib
import copy
import csv
import gc
import hashlib
import io
import json
import math
import multiprocessing as mp
import os
import platform
import random
import shutil
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image
from tqdm.auto import tqdm
from yolox.data import COCODataset

CLASS_NAMES = ['person', 'bicycle', 'motorbike', 'car', 'bus']
CATEGORIES = [{'id': i + 1, 'name': n} for i, n in enumerate(CLASS_NAMES)]
YOLOX_COMMIT = '419778480ab6ec0590e5d3831b3afb3b46ab2aa3'


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(tmp, path)


def write_csv(path, rows, fields=None):
    rows = list(rows)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.part')
    with tmp.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields or list(rows[0]) if rows else fields or [])
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_relative(name):
    p = PurePosixPath(str(name).replace('\\', '/'))
    if p.is_absolute() or '..' in p.parts or not p.parts or ':' in p.parts[0]:
        raise ValueError('Unsafe image path: ' + str(name))
    return p.as_posix()


def validate_coco(d, expected_images=None, expected_source=None):
    cats = {int(c['id']): c['name'] for c in d['categories']}
    if cats != {c['id']: c['name'] for c in CATEGORIES}:
        raise ValueError('COCO must use exactly class IDs 1 through 5: ' + ', '.join(CLASS_NAMES))
    images = d['images']
    ids = {int(i['id']) for i in images}
    if not images or len(ids) != len(images):
        raise ValueError('Image list is empty or contains duplicate image IDs')
    if expected_images is not None and len(images) != expected_images:
        raise ValueError(f'Found {len(images)} images, expected {expected_images}. Prepare the dataset first.')
    lookup = {int(i['id']): i for i in images}
    paths = set()
    for im in images:
        p = safe_relative(im['file_name'])
        if p in paths:
            raise ValueError('Duplicate file_name: ' + p)
        paths.add(p)
        if expected_source and (im.get('source', expected_source) != expected_source or not p.startswith(expected_source + '/')):
            raise ValueError('Unexpected source in protocol: ' + p)
        if im['width'] <= 0 or im['height'] <= 0:
            raise ValueError('Invalid image size')
    ann_ids = set()
    for a in d.get('annotations', []):
        if a['id'] in ann_ids or a['image_id'] not in ids or a['category_id'] not in cats:
            raise ValueError('Duplicate annotation ID or invalid image/class reference')
        ann_ids.add(a['id'])
        x, y, w, h = map(float, a['bbox'])
        im = lookup[a['image_id']]
        if not all(math.isfinite(v) for v in [x, y, w, h]) or min(w, h) <= 0:
            raise ValueError('Empty or non-finite bounding box')
        if x < -1e-4 or y < -1e-4 or x+w > im['width']+1e-4 or y+h > im['height']+1e-4:
            raise ValueError('Bounding box exceeds image bounds. Check the source audit: ' + im['file_name'])
    return d


def evaluation_view(protocol, source_all):
    """Restore difficult boxes for these image IDs, so VOC matching can ignore them.

    Source JSON is never modified. COCO metrics below include all valid source boxes;
    VOC metrics separately apply VOC difficult/ignore matching semantics.
    """
    lookup = {i['id']: i for i in protocol['images']}
    full = {i['id']: i for i in source_all['images']}
    if set(lookup) - set(full):
        raise ValueError('The protocol contains an image ID missing from the source annotations')
    for ident, im in lookup.items():
        if im['file_name'] != full[ident]['file_name']:
            raise ValueError('Protocol paths differ from the source paths. Rebuild the protocol files.')
    return {'info': {'description': 'Paper1 S1-ref evaluation view; normalized source GT'},
            'images': copy.deepcopy(protocol['images']),
            'categories': copy.deepcopy(protocol['categories']),
            'annotations': [copy.deepcopy(a) for a in source_all['annotations'] if a['image_id'] in lookup]}


def stage_images(cfg, images):
    root = Path(cfg['DATA_ROOT']).resolve()
    local = Path(cfg['LOCAL_ROOT']) / 'images'
    local.mkdir(parents=True, exist_ok=True)
    unique = {safe_relative(i['file_name']): i for i in images}
    pairs = []
    needed = 0
    for name in unique:
        src = (root / name).resolve()
        if root not in src.parents or not src.is_file():
            raise FileNotFoundError('Missing source image: ' + str(root / name))
        dst = local / name
        size = src.stat().st_size
        if not dst.is_file() or dst.stat().st_size != size:
            needed += size
        pairs.append((src, dst, size))
    if shutil.disk_usage(local).free < needed + 2*1024**3:
        raise OSError(f'The local cache needs approximately {needed/1024**3:.2f} GiB plus 2 GiB of headroom.')

    def one(pair):
        src, dst, size = pair
        if dst.is_file() and dst.stat().st_size == size:
            return 'reused'
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name+'.part')
        shutil.copyfile(src, tmp)
        if tmp.stat().st_size != size:
            raise OSError('Incomplete image copy: ' + str(dst))
        with Image.open(tmp) as im:
            im.verify()
        os.replace(tmp, dst)
        return 'copied'

    with ThreadPoolExecutor(max_workers=cfg['COPY_WORKERS']) as pool:
        counts = Counter(tqdm(pool.map(one, pairs), total=len(pairs), desc='Staging dataset images in the local cache'))
    print('Cached images:', dict(counts), '. Source dataset images were preserved.')
    return local


def prepare_train(cfg):
    root = Path(cfg['DATA_ROOT'])
    for p in ['VOC/_SUCCESS.json', 'protocols/PA/train_clean.json', 'protocols/PA/val_clean.json', 'VOC/annotations/all.json']:
        if not (root/p).is_file():
            raise FileNotFoundError('Missing ' + str(root/p) + '. Prepare VOC/P-A before continuing.')
    train_p = root/'protocols/PA/train_clean.json'
    val_p = root/'protocols/PA/val_clean.json'
    full_p = root/'VOC/annotations/all.json'
    train = validate_coco(read_json(train_p), 8111, 'VOC')
    val_protocol = validate_coco(read_json(val_p), 2734, 'VOC')
    if {i['id'] for i in train['images']} & {i['id'] for i in val_protocol['images']}:
        raise ValueError('The training and validation splits share image IDs')
    if {i['file_name'] for i in train['images']} & {i['file_name'] for i in val_protocol['images']}:
        raise ValueError('The training and validation splits share image paths')
    # The pinned P-A training list excludes difficult boxes. Never silently change it.
    if any(a.get('difficult', 0) or a.get('iscrowd', 0) for a in train['annotations']):
        raise ValueError('The P-A training annotations contain difficult or crowd labels. Check the dataset preparation protocol.')
    counts = Counter(a['category_id'] for a in train['annotations'])
    if counts != {1: 13256, 2: 1064, 3: 1052, 4: 3267, 5: 822}:
        raise ValueError('Training labels do not match the pinned IA-YOLO list: ' + str(dict(counts)))
    val = validate_coco(evaluation_view(val_protocol, read_json(full_p)), 2734, 'VOC')
    local = Path(cfg['LOCAL_ROOT'])
    stage_images(cfg, train['images'] + val['images'])
    write_json(local/'annotations/train_clean.json', train)
    write_json(local/'annotations/val_clean.json', val)
    meta = {'train_images': len(train['images']), 'train_boxes': len(train['annotations']),
            'val_images': len(val['images']), 'val_boxes_including_difficult': len(val['annotations']),
            'source_hashes': {p: sha256(root/p) for p in [
                'protocols/PA/train_clean.json', 'protocols/PA/val_clean.json', 'VOC/annotations/all.json']},
            'train_policy': 'Pinned P-A protocol, difficult excluded upstream',
            'coco_policy': 'All valid normalized source boxes, including difficult; standard COCOeval',
            'voc_policy': 'Continuous coordinates; difficult ignored in matching; AP integral and VOC2007 11-point both reported',
            'test_data_loaded': False}
    write_json(local/'prepared_train.json', meta)
    write_json(Path(cfg['OUTPUT_ROOT'])/f'{OFFLINE_VARIANT}_preparation.json', meta)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return meta


def seed_all(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed % 2**32)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    import cv2
    import torch
    cv2.setNumThreads(1)
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_exp(cfg, seed):
    from yolox.exp import Exp
    exp = Exp()
    exp.depth, exp.width = 0.33, 0.50
    exp.num_classes = 5
    exp.seed = seed
    exp.data_dir = cfg['LOCAL_ROOT']
    exp.train_ann, exp.val_ann = 'train_clean.json', 'val_clean.json'
    exp.input_size = exp.test_size = (640, 640)
    exp.max_epoch, exp.warmup_epochs, exp.no_aug_epochs = 80, 5, 15
    exp.data_num_workers = cfg['NUM_WORKERS']
    exp.test_conf, exp.nmsthre = cfg['CONF_THRESHOLD'], cfg['NMS_THRESHOLD']
    exp.ema = True
    exp.save_history_ckpt = False
    return exp


def build_train_dataset(exp):
    from yolox.data import TrainTransform, MosaicDetection
    base = FixedFogCOCO(data_dir=exp.data_dir, json_file=exp.train_ann, name='images',
                       img_size=exp.input_size, cache=False,
                       preproc=TrainTransform(max_labels=50, flip_prob=exp.flip_prob, hsv_prob=exp.hsv_prob))
    dataset = MosaicDetection(base, img_size=exp.input_size,
        preproc=TrainTransform(max_labels=120, flip_prob=exp.flip_prob, hsv_prob=exp.hsv_prob),
        degrees=exp.degrees, translate=exp.translate, mosaic_scale=exp.mosaic_scale,
        mixup_scale=exp.mixup_scale, shear=exp.shear, enable_mixup=exp.enable_mixup,
        mosaic_prob=exp.mosaic_prob, mixup_prob=exp.mixup_prob)
    return dataset


def epoch_loader(dataset, cfg, seed, epoch, no_aug):
    import torch
    from yolox.data import YoloBatchSampler
    dataset._dataset.start_fog_epoch(cfg, seed, epoch)
    epoch_seed = seed*1000003 + epoch
    sampler = torch.utils.data.RandomSampler(dataset, generator=torch.Generator().manual_seed(epoch_seed))
    bs = YoloBatchSampler(sampler, cfg['BATCH_SIZE'], drop_last=False, mosaic=not no_aug)
    return torch.utils.data.DataLoader(dataset, batch_sampler=bs, num_workers=cfg['NUM_WORKERS'],
        pin_memory=True, worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(epoch_seed+1777), persistent_workers=False,
        multiprocessing_context=worker_context() if cfg['NUM_WORKERS'] else None)


def torch_load(path):
    import torch
    # Only the official COCO checkpoint and this notebook's own checkpoints are loaded.
    return torch.load(path, map_location='cpu', weights_only=False)


def load_pretrained(model, path):
    state = torch_load(path)['model']
    current = model.state_dict()
    reset = {k for k in current if k.startswith('head.cls_preds.')}
    compatible = {k: v for k, v in state.items() if k in current and k not in reset and current[k].shape == v.shape}
    missing = set(current)-set(compatible)-reset
    if missing:
        raise ValueError('Invalid YOLOX-S checkpoint. Missing: '+str(sorted(missing)[:10]))
    result = model.load_state_dict(compatible, strict=False)
    if set(result.missing_keys) != reset:
        raise ValueError('The classification head was initialized incorrectly')
    return {'loaded_tensors':len(compatible), 'reset_classification_tensors':sorted(reset), 'pretrained_sha256':sha256(path)}


def cpu_tree(obj):
    import torch
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: cpu_tree(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [cpu_tree(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(cpu_tree(v) for v in obj)
    return obj


def verified_copy(src, dst):
    src, dst = Path(src), Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name+'.part')
    shutil.copyfile(src, tmp)
    expected = sha256(src)
    if tmp.stat().st_size != src.stat().st_size or sha256(tmp) != expected:
        raise OSError('The local checkpoint copy failed SHA-256 verification: '+str(dst))
    os.replace(tmp, dst)
    return {'file':dst.name, 'bytes':dst.stat().st_size, 'sha256':expected}


def save_resume(run, cfg, state):
    import torch
    checkpoints = Path(run)/'checkpoints'
    checkpoints.mkdir(parents=True, exist_ok=True)
    local = Path(cfg['LOCAL_ROOT'])/'checkpoint_pending.pth'
    torch.save(cpu_tree(state), local)
    # Two alternating slots keep the previous epoch intact if the current copy is interrupted.
    slot = checkpoints/f'resume_slot_{state["completed_epochs"] % 2}.pth'
    receipt = verified_copy(local, slot)
    receipt.update(completed_epochs=state['completed_epochs'], signature=state['signature'])
    write_json(slot.with_suffix('.json'), receipt)
    write_json(checkpoints/'latest.json', receipt)
    local.unlink(missing_ok=True)
    print(f'Saved locally: epoch {state["completed_epochs"]}/80 → {slot.name}')


def find_resume(run, signature):
    ck = Path(run)/'checkpoints'
    good = []
    bad = []
    for receipt in ck.glob('resume_slot_*.json') if ck.exists() else []:
        try:
            info = read_json(receipt)
            if info['signature'] != signature:
                raise ValueError('signature mismatch')
            p = ck/info['file']
            if p.stat().st_size != info['bytes'] or sha256(p) != info['sha256']:
                raise ValueError('checksum mismatch')
            good.append((info['completed_epochs'], p))
        except Exception as e:
            bad.append(receipt.name+': '+str(e))
    if bad:
        print('Invalid checkpoint. Trying the other resume slot:', '; '.join(bad))
    if not good:
        if bad or (ck.exists() and any(ck.glob('*.pth'))):
            raise RuntimeError('Checkpoints exist but none of the resume slots are valid. Training was stopped to preserve the run.')
        return None
    return max(good, key=lambda x:x[0])[1]


def save_ema_snapshot(run, cfg, ema, epoch, signature, seed):
    import torch
    local = Path(cfg['LOCAL_ROOT'])/'ema_snapshot.pth'
    torch.save(cpu_tree({'model':ema.ema.state_dict(),'completed_epochs':epoch,
                        'signature':signature,'seed':seed,'categories':CATEGORIES}),local)
    name = f'final_epoch_{epoch:03}.pth' if epoch==80 else f'epoch_{epoch:03}.pth'
    target = Path(run)/'checkpoints'/name
    receipt = verified_copy(local,target)
    receipt.update(completed_epochs=epoch,signature=signature)
    write_json(target.with_suffix('.json'),receipt)
    local.unlink(missing_ok=True)
    return target


def run_identity(cfg, seed, prepared):
    import torch, torchvision
    protocol = {k:cfg[k] for k in ['BATCH_SIZE','NUM_WORKERS','CONF_THRESHOLD','NMS_THRESHOLD','MAX_PREDICTIONS_PER_IMAGE']}
    protocol.update(protocol='PA', variant=OFFLINE_VARIANT, seed=seed, model='YOLOX-S', epochs=80,
        warmup_epochs=5, no_aug_epochs=15, input_size=[640,640], multiscale_range=5,
        ema=True, fp16=True, cache_img=False, augmentation='YOLOX default mosaic/mixup/HSV/flip',
        epoch_sampling='finite random permutation, ceil(N/batch) batches, last batch retained',
        source_hashes=prepared['source_hashes'], pretrained_sha256=sha256(cfg['PRETRAINED']),
        code_sha256=sha256(__file__), yolox_commit=YOLOX_COMMIT,
        torch_version=torch.__version__, torchvision_version=torchvision.__version__,
        categories=CATEGORIES, fog_plan=cfg['FOG_PLAN'], p_haze=2/3,
        p_light_given_haze=0.5, fog_draw_unit='individual source image load')
    protocol.update(
        training_fog_mode='IA-YOLO pseudo-depth with per-image contrast control, one PNG per level and source ID',
        fixed_fog_manifest_sha256=cfg['OFFLINE_ASSETS']['manifest_sha256'],
        fixed_fog_recipe_sha256=cfg['OFFLINE_ASSETS']['recipe_sha256'],
    )
    signature = hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest()
    return protocol, signature


def bind_run_config(run,cfg,protocol,signature,gpu_name):
    run = Path(run)
    path = run/'run_config.json'
    previous = read_json(path) if path.exists() else {}
    active_hash = protocol['code_sha256']
    if previous and previous['signature'] != signature:
        raise ValueError('Configuration, data, or calibration differs from the saved run. Set a new OUTPUT_ROOT for a new run.')
    versions=run/'code_versions';versions.mkdir(parents=True,exist_ok=True)
    old_code=run/'paper1_s1_ref.py'
    if old_code.is_file():
        shutil.copyfile(old_code,versions/(sha256(old_code)+'.py'))
    shutil.copyfile(__file__,versions/(active_hash+'.py'))
    record={**previous,'signature':signature,'protocol':protocol,'active_code_sha256':active_hash,
            'data_root':cfg['DATA_ROOT'],'gpu':gpu_name,'python':platform.python_version(),
            'runtime_control':cfg,'checkpoint_policy':{
                'best':'max COCO_AP50_95 on clean VOC validation; strict improvement; EMA weights',
                'best_validation_interval':cfg['VAL_EVERY'],'report':'final_epoch_080.pth',
                'resume':'latest verified epoch boundary, raw model + EMA + optimizer + scaler'}}
    write_json(path,record)
    shutil.copyfile(__file__,old_code)
    return protocol,signature


def update_best(run,cfg,weights,epoch,signature,seed,metric,origin='live_validation'):
    """Save best only from clean VOC validation; RTTS never enters this function."""
    import torch
    score=float(metric['COCO_AP50_95'])
    if not math.isfinite(score):raise ValueError('Non-finite validation score')
    run=Path(run);target=run/'checkpoints/best_val.pth';receipt=target.with_suffix('.json')
    if target.exists()!=receipt.exists():
        raise RuntimeError('The best checkpoint or receipt is missing. Check the saved files before continuing.')
    previous=read_json(receipt) if receipt.exists() else None
    if previous:
        if previous['signature']!=signature or sha256(target)!=previous['sha256']:
            raise RuntimeError('The best checkpoint configuration or checksum does not match. The saved checkpoint was preserved.')
        if score<=previous['selection_score']:return False
    local=Path(cfg['LOCAL_ROOT'])/'best_pending.pth'
    torch.save(cpu_tree({'model':weights,'completed_epochs':epoch,'signature':signature,'seed':seed,
                        'categories':CATEGORIES,'selection_metric':'COCO_AP50_95',
                        'selection_score':score,'selection_dataset':'VOC_clean_validation'}),local)
    meta=verified_copy(local,target)
    meta.update(completed_epochs=epoch,signature=signature,selection_metric='COCO_AP50_95',
                selection_score=score,selection_dataset='VOC_clean_validation',origin=origin,
                report_policy='Archival best only. Main paper result uses final epoch 80.')
    write_json(receipt,meta);local.unlink(missing_ok=True)
    print(f'New best VOC validation: epoch {epoch}, COCO AP50:95={score:.4f} → best_val.pth')
    return True


def validate_and_archive(run,cfg,ema,epoch,signature,seed,reuse_metrics=False):
    run=Path(run);annotation=Path(cfg['LOCAL_ROOT'])/'annotations/val_clean.json'
    target=run/'validation'/f'epoch_{epoch:03}'
    file=target/'metrics.json'
    metric=read_json(file) if reuse_metrics and file.is_file() else None
    if metric is None or metric.get('annotation_sha256')!=sha256(annotation):
        metric=evaluate_model(cfg,ema.ema,annotation,target,save_predictions=False)
    update_best(run,cfg,ema.ema.state_dict(),epoch,signature,seed,metric)
    hazy_annotation = Path(cfg['LOCAL_ROOT'])/'annotations/val_hazy.json'
    hazy_target = run/'validation_hazy'/f'epoch_{epoch:03}'
    hazy_file = hazy_target/'metrics.json'
    hazy_metric = read_json(hazy_file) if reuse_metrics and hazy_file.is_file() else None
    if hazy_metric is None or hazy_metric.get('annotation_sha256') != sha256(hazy_annotation):
        hazy_metric = evaluate_model(cfg, ema.ema, hazy_annotation, hazy_target, save_predictions=False)
    write_json(run/'validation_hazy/latest.json', {'epoch':epoch, **hazy_metric})
    write_json(run/'validation/latest.json',{'epoch':epoch,**metric})
    return metric


def run_seed(cfg, seed):
    import torch
    from yolox.utils import ModelEMA
    if not torch.cuda.is_available():
        raise RuntimeError('S1-ref requires a CUDA-capable NVIDIA GPU in PyTorch.')
    if cfg['BATCH_SIZE'] not in [16,32]:
        raise ValueError('Use batch size 16 or 32 and keep it consistent across variants.')
    if cfg['STOP_AFTER_EPOCH'] is not None and not 1 <= cfg['STOP_AFTER_EPOCH'] <= 80:
        raise ValueError('Use STOP_AFTER_EPOCH from 1 through 80, or None to run all 80 epochs.')
    if not cfg.get('OFFLINE_ASSETS'):
        raise RuntimeError('Prepare the offline fog training images first.')
    prepared = read_json(Path(cfg['LOCAL_ROOT'])/'prepared_train.json')
    if not cfg.get('FOG_PLAN'):
        raise RuntimeError('Prepare the IA-YOLO fog renderer first.')
    if sha256(Path(cfg['LOCAL_ROOT'])/'annotations/val_hazy.json') != cfg['FOG_PLAN']['validation_annotation_sha256']:
        raise ValueError('The foggy validation list differs from the saved list.')
    if cfg['VAL_EVERY']<1 or cfg['SNAPSHOT_EVERY']<1:
        raise ValueError('VAL_EVERY and SNAPSHOT_EVERY must be at least 1')
    for p,h in prepared['source_hashes'].items():
        if sha256(Path(cfg['DATA_ROOT'])/p) != h:
            raise ValueError('Data changed after preparation: '+p)
    seed_all(seed)
    exp = make_exp(cfg, seed)
    protocol, signature = run_identity(cfg, seed, prepared)
    run = Path(cfg['OUTPUT_ROOT'])/f'PA_{OFFLINE_VARIANT}_seed{seed}'
    run.mkdir(parents=True, exist_ok=True)
    protocol,signature=bind_run_config(run,cfg,protocol,signature,torch.cuda.get_device_name(0))
    model = exp.get_model().cuda()
    optimizer = exp.get_optimizer(cfg['BATCH_SIZE'])
    ema = ModelEMA(model,0.9998)
    scaler = torch.amp.GradScaler('cuda', enabled=True)
    resume = find_resume(run, signature)
    completed, history = 0, []
    if resume:
        saved = torch_load(resume)
        model.load_state_dict(saved['raw_model'])
        ema.ema.load_state_dict(saved['model'])
        ema.updates = saved['ema_updates']
        optimizer.load_state_dict(saved['optimizer'])
        for state in optimizer.state.values():
            for k,v in state.items():
                if isinstance(v,torch.Tensor):state[k]=v.cuda()
        scaler.load_state_dict(saved['scaler'])
        completed, history = saved['completed_epochs'], saved['history']
        print(f'Resuming {run.name} at epoch {completed+1} ({completed}/80 complete).')
        del saved
    else:
        initial = load_pretrained(model, cfg['PRETRAINED'])
        ema.ema.load_state_dict(model.state_dict())
        write_json(run/'pretrained_load.json', initial)
    dataset = build_train_dataset(exp)
    if len(dataset)!=8111:
        raise ValueError('The training loader must have 8,111 images')
    steps = math.ceil(len(dataset)/cfg['BATCH_SIZE'])
    scheduler = exp.get_lr_scheduler(exp.basic_lr_per_img*cfg['BATCH_SIZE'], steps)
    stop = cfg['STOP_AFTER_EPOCH'] or 80
    try:
        # An interruption after saving the resume slot but before validation can be repaired.
        if completed and (completed%cfg['VAL_EVERY']==0 or completed in [1,80]):
            validate_and_archive(run,cfg,ema,completed,signature,seed,reuse_metrics=True)
        for epoch in range(completed,stop):
            seed_all(seed*1000003+epoch)
            no_aug = epoch >= 65  # Exactly epochs 66..80: 15 epochs without mosaic/mixup.
            model.head.use_l1 = no_aug
            loader = epoch_loader(dataset,cfg,seed,epoch,no_aug)
            model.train()
            totals = Counter()
            input_size = exp.input_size
            t0 = time.time()
            bar = tqdm(loader,total=steps,desc=f'{run.name} epoch {epoch+1}/80')
            for step,(imgs,targets,_,_) in enumerate(bar):
                imgs = imgs.cuda(non_blocking=True).float()
                targets = targets.cuda(non_blocking=True).float()
                imgs,targets = exp.preprocess(imgs,targets,input_size)
                optimizer.zero_grad(set_to_none=True)
                # Save tensors for backward in RAM to preserve batch 16 on small GPUs.
                with torch.autograd.graph.save_on_cpu(), torch.autocast(device_type='cuda',dtype=torch.float16):
                    losses = model(imgs,targets)
                loss = losses['total_loss']
                if not torch.isfinite(loss):
                    raise FloatingPointError('Non-finite loss. The previous epoch checkpoint was preserved.')
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                ema.update(model)
                global_step = epoch*steps+step+1
                lr = scheduler.update_lr(global_step)
                for group in optimizer.param_groups:group['lr']=lr
                for k,v in losses.items():totals[k]+=float(v.detach()) if hasattr(v,'detach') else float(v)
                if step%10==0:
                    bar.set_postfix(loss=f'{float(loss.detach()):.3f}',lr=f'{lr:.5g}',size=input_size[0])
                if global_step%10==0:
                    side = random.randint(15,25)*32
                    input_size=(side,side)
            reads = dataset._dataset.fog_epoch_counts()
            total_reads = sum(reads.values())
            if total_reads < len(dataset):
                raise RuntimeError('Missing image-read counters for this epoch.')
            fog_fraction = (reads['light_reads'] + reads['dense_reads']) / total_reads
            print(f'Epoch {epoch+1}: {reads}, fog fraction {fog_fraction:.2%}.')
            row={'epoch':epoch+1,'train_seconds':time.time()-t0,'batches':steps,
                 'source_anchors':len(dataset), **reads, 'fog_fraction':fog_fraction, 'fog_mode':'offline_fixed',
                 'within_target_1pp':abs(fog_fraction-2/3)<=0.01,
                 'mosaic_mixup_enabled':not no_aug,'lr':lr,
                 **{k:v/steps for k,v in totals.items()}}
            history.append(row)
            state={'schema':'paper1-s1-ref-controlled-c-resume-v1','signature':signature,'completed_epochs':epoch+1,
                   'model':ema.ema.state_dict(),'raw_model':model.state_dict(),
                   'ema_updates':ema.updates,'optimizer':optimizer.state_dict(),'scaler':scaler.state_dict(),
                   'history':history,'seed':seed,'rng_python':random.getstate(),'rng_numpy':np.random.get_state(),
                   'rng_torch':torch.get_rng_state(),'rng_cuda':torch.cuda.get_rng_state_all(),
                   'resume_policy':'epoch boundary; interrupted current epoch is repeated; per-epoch seeded workers'}
            save_resume(run,cfg,state)
            write_csv(run/'train_history.csv',history)
            completed=epoch+1
            if completed % cfg['SNAPSHOT_EVERY'] == 0 or completed == 80:
                save_ema_snapshot(run,cfg,ema,completed,signature,seed)
            write_json(run/'status.json',{'status':'trained' if completed==80 else 'paused_or_running',
                       'completed_epochs':completed,'next_epoch':completed+1 if completed<80 else None})
            if completed % cfg['VAL_EVERY'] == 0 or completed in [1,80]:
                metric=validate_and_archive(run,cfg,ema,completed,signature,seed)
                print('VOC validation (best checkpoint for reference, epoch 80 for reporting):',metric['COCO_AP50'],metric['COCO_AP50_95'])
            del loader
            gc.collect()
        # Recover final EMA export if the process stopped after the epoch-80 resume save.
        if completed==80:
            final=run/'checkpoints/final_epoch_080.pth'
            receipt=final.with_suffix('.json')
            valid=final.is_file() and receipt.is_file()
            if valid:
                info=read_json(receipt)
                valid=info.get('signature')==signature and info.get('sha256')==sha256(final)
            if not valid:save_ema_snapshot(run,cfg,ema,80,signature,seed)
            write_json(run/'status.json',{'status':'trained','completed_epochs':80,'next_epoch':None})
        # A stop after one epoch keeps the 80-epoch scheduler and can be resumed unchanged.
        print(f'{run.name}: {completed}/80 epochs complete. Checkpoint:',run/'checkpoints')
        return {'seed':seed,'completed_epochs':completed,'run_dir':str(run)}
    except BaseException as e:
        write_json(run/'interruption.json',{'type':type(e).__name__,'message':str(e),
                   'completed_epochs':completed,'resume':'Rerun the same command to resume from the verified epoch slot.'})
        raise
    finally:
        del model,ema,optimizer,scaler,dataset
        gc.collect()
        torch.cuda.empty_cache()


def voc_ap(rec, prec, use_07=False):
    if use_07:
        return sum(float(np.max(prec[rec>=t])) if np.any(rec>=t) else 0.0 for t in np.arange(0,1.1,.1))/11
    r=np.concatenate(([0.],rec,[1.]))
    p=np.concatenate(([0.],prec,[0.]))
    for i in range(len(p)-2,-1,-1):p[i]=max(p[i],p[i+1])
    idx=np.where(r[1:]!=r[:-1])[0]
    return float(np.sum((r[idx+1]-r[idx])*p[idx+1]))


def voc_metrics(gt,predictions):
    """VOC matching at IoU >= .5 in continuous 0-based coordinates, no inclusive +1.

    Matching a difficult object is ignored (not FP). Both AP integrations are named,
    so neither is mislabeled as the exact evaluator of an external paper.
    """
    out={}
    for cat in CATEGORIES:
        grouped=defaultdict(list)
        for a in gt['annotations']:
            if a['category_id']==cat['id']:grouped[a['image_id']].append(a)
        matched=set()
        npos=sum(not (a.get('difficult',0) or a.get('iscrowd',0) or a.get('ignore',0)) for aa in grouped.values() for a in aa)
        pp=sorted((p for p in predictions if p['category_id']==cat['id']),key=lambda p:-p['score'])
        tp=np.zeros(len(pp));fp=np.zeros(len(pp))
        for k,p in enumerate(pp):
            aa=grouped[p['image_id']]
            if not aa:fp[k]=1;continue
            b=np.array([a['bbox'] for a in aa],dtype=float)
            x,y,w,h=map(float,p['bbox'])
            inter=np.maximum(0,np.minimum(x+w,b[:,0]+b[:,2])-np.maximum(x,b[:,0]))*np.maximum(0,np.minimum(y+h,b[:,1]+b[:,3])-np.maximum(y,b[:,1]))
            ious=inter/np.maximum(w*h+b[:,2]*b[:,3]-inter,np.finfo(float).eps)
            j=int(np.argmax(ious))
            if ious[j]<.5:fp[k]=1;continue
            a=aa[j]
            if a.get('difficult',0) or a.get('iscrowd',0) or a.get('ignore',0):continue
            key=(p['image_id'],a['id'])
            if key in matched:fp[k]=1
            else:tp[k]=1;matched.add(key)
        tp=np.cumsum(tp);fp=np.cumsum(fp)
        rec=tp/max(npos,1);prec=tp/np.maximum(tp+fp,np.finfo(float).eps)
        out[cat['name']]={'AP50_integral':100*voc_ap(rec,prec) if npos else None,
                         'AP50_11point':100*voc_ap(rec,prec,True) if npos else None,'positive_gt':int(npos)}
    valid=[v for v in out.values() if v['positive_gt']]
    return {'VOC_AP50_integral':float(np.mean([v['AP50_integral'] for v in valid])) if valid else None,
            'VOC_AP50_11point':float(np.mean([v['AP50_11point'] for v in valid])) if valid else None,
            'VOC_per_class':out,'VOC_coordinate_convention':'0-based continuous xywh; IoU>=0.5; difficult ignored'}


def score_predictions(gt,predictions):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt=copy.deepcopy(gt)
    gt.setdefault('info',{})
    cg=COCO();cg.dataset=gt;cg.createIndex()
    if predictions:
        dt=cg.loadRes(copy.deepcopy(predictions))
    else:
        dt=COCO();dt.dataset={**copy.deepcopy(gt),'annotations':[]};dt.createIndex()
    ev=COCOeval(cg,dt,'bbox')
    ev.params.imgIds=[i['id'] for i in gt['images']]
    ev.params.catIds=[c['id'] for c in CATEGORIES]
    with contextlib.redirect_stdout(io.StringIO()) as stream:
        ev.evaluate();ev.accumulate();ev.summarize()
    result={'COCO_AP50_95':float(ev.stats[0]*100),'COCO_AP50':float(ev.stats[1]*100),
            'COCO_AP75':float(ev.stats[2]*100),
            'COCO_AP_small':float(ev.stats[3]*100) if ev.stats[3]>=0 else None,
            'COCO_AP_medium':float(ev.stats[4]*100) if ev.stats[4]>=0 else None,
            'COCO_AP_large':float(ev.stats[5]*100) if ev.stats[5]>=0 else None,
            'COCO_policy':'Standard pycocotools; all valid source boxes including difficult; maxDets=100',
            'images':len(gt['images']),'source_boxes':len(gt['annotations']),'predictions':len(predictions),
            'summary':stream.getvalue(), **voc_metrics(gt,predictions)}
    precision=ev.eval['precision']
    result['COCO_per_class']={}
    for index,cat in enumerate(CATEGORIES):
        allp=precision[:,:,index,0,-1];p50=precision[0,:,index,0,-1]
        result['COCO_per_class'][cat['name']]={
            'AP50_95':float(allp[allp>=0].mean()*100) if np.any(allp>=0) else None,
            'AP50':float(p50[p50>=0].mean()*100) if np.any(p50>=0) else None}
    return result


def evaluate_model(cfg,model,annotation,output,save_predictions=True):
    import torch
    from yolox.data import ValTransform
    from yolox.utils import postprocess
    annotation=Path(annotation);output=Path(output)
    gt=read_json(annotation)
    validate_coco(gt)
    dataset=LocalCOCO(data_dir=cfg['LOCAL_ROOT'],json_file=str(annotation.resolve()),name='images',
                        img_size=(640,640),preproc=ValTransform(),cache=False)
    loader=torch.utils.data.DataLoader(dataset,batch_size=cfg['EVAL_BATCH_SIZE'],shuffle=False,
                num_workers=cfg['NUM_WORKERS'],pin_memory=True)
    lookup={i['id']:i for i in gt['images']}
    predictions=[]
    was_training=model.training
    device=next(model.parameters()).device
    use_amp=device.type=='cuda'
    model.eval()
    start=time.time()
    with torch.inference_mode():
        for imgs,_,info,ids in tqdm(loader,desc='Evaluating '+output.name):
            imgs=imgs.to(device,non_blocking=True).float()
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=use_amp):
                raw=model(imgs)
            outputs=postprocess(raw.float(),5,cfg['CONF_THRESHOLD'],cfg['NMS_THRESHOLD'],class_agnostic=False)
            for result,ident in zip(outputs,ids):
                if result is None:continue
                ident=int(ident);im=lookup[ident]
                result=result.detach().cpu().numpy()
                result=result[np.argsort(-(result[:,4]*result[:,5]),kind='stable')[:cfg['MAX_PREDICTIONS_PER_IMAGE']]]
                scale=min(640/im['height'],640/im['width'])
                for x1,y1,x2,y2,obj,cls_score,cls in result:
                    x1,x2=np.clip(np.array([x1,x2])/scale,0,im['width'])
                    y1,y2=np.clip(np.array([y1,y2])/scale,0,im['height'])
                    if x2<=x1 or y2<=y1:continue
                    predictions.append({'image_id':ident,'category_id':int(cls)+1,
                        'bbox':[float(x1),float(y1),float(x2-x1),float(y2-y1)],'score':float(obj*cls_score)})
    result=score_predictions(gt,predictions)
    result.update(wall_seconds=time.time()-start,annotation_sha256=sha256(annotation),
                  confidence_threshold=cfg['CONF_THRESHOLD'],nms_threshold=cfg['NMS_THRESHOLD'])
    write_json(output/'metrics.json',result)
    if save_predictions:write_json(output/'predictions_coco.json',predictions)
    write_csv(output/'per_class.csv',[{'class':n,**result['COCO_per_class'][n],
        'VOC_AP50_integral':result['VOC_per_class'][n]['AP50_integral'],
        'VOC_AP50_11point':result['VOC_per_class'][n]['AP50_11point']} for n in CLASS_NAMES])
    model.train(was_training)
    return result


def evaluate_final(cfg,seed,rtts_annotation):
    import torch
    run=Path(cfg['OUTPUT_ROOT'])/f'PA_{OFFLINE_VARIANT}_seed{seed}'
    ckpt=run/'checkpoints/final_epoch_080.pth'
    receipt=ckpt.with_suffix('.json')
    if not ckpt.is_file() or not receipt.is_file():
        print(f'{run.name}: requires a completed epoch-80 checkpoint for RTTS evaluation.');return None
    meta=read_json(receipt)
    if sha256(ckpt)!=meta['sha256']:
        raise OSError('Final checkpoint SHA-256 mismatch')
    protocol=read_json(run/'run_config.json')
    if meta['signature']!=protocol['signature']:
        raise ValueError('Checkpoint does not match the run configuration')
    if protocol['protocol'].get('fog_plan') != cfg.get('FOG_PLAN'):
        raise ValueError('The current fog recipe differs from the checkpoint configuration.')
    root=Path(cfg['DATA_ROOT'])
    if not (root/'RTTS/_SUCCESS.json').is_file():
        raise FileNotFoundError('Missing RTTS normalization marker. Prepare the RTTS dataset before evaluation.')
    for key in ['CONF_THRESHOLD','NMS_THRESHOLD','MAX_PREDICTIONS_PER_IMAGE']:
        if cfg[key]!=protocol['protocol'][key]:
            raise ValueError('Evaluation differs from the saved configuration: '+key)
    model=make_exp(cfg,seed).get_model().cuda()
    saved=torch_load(ckpt)
    if (saved['completed_epochs'], saved['seed'], saved['signature']) != (80, seed, protocol['signature']):
        raise ValueError('Expected an epoch-80 checkpoint')
    model.load_state_dict(saved['model']);model.eval();del saved
    try:
        results={}
        for name,p in [
            ('VOC_clean', Path(cfg['LOCAL_ROOT'])/'annotations/val_clean.json'),
            ('VOC_hazy', Path(cfg['LOCAL_ROOT'])/'annotations/val_hazy.json'),
            ('RTTS', rtts_annotation),
        ]:
            dest=run/'evaluation'/name
            old=dest/'metrics.json'
            pred=dest/'predictions_coco.json'
            if old.is_file() and pred.is_file():
                previous=read_json(old)
                if previous.get('checkpoint_sha256')==meta['sha256'] and previous.get('annotation_sha256')==sha256(p):
                    results[name]=previous;print('Reusing cached evaluation:',name);continue
            result=evaluate_model(cfg,model,p,dest)
            result.update(checkpoint_sha256=meta['sha256'],checkpoint_epoch=80,seed=seed,
                          run_signature=protocol['signature'])
            if name=='RTTS':
                repair=root/'RTTS/metadata/bbox_repair_summary.json'
                result['source_annotation_repairs']=read_json(repair) if repair.exists() else 'See RTTS metadata/bbox_repairs.csv'
            write_json(old,result);results[name]=result
        write_json(run/'evaluation/results.json',results)
        print('S1-ref results:',{k:{m:v[m] for m in ['COCO_AP50','COCO_AP50_95','VOC_AP50_integral','VOC_AP50_11point']} for k,v in results.items()})
        return results
    finally:
        del model
        gc.collect();torch.cuda.empty_cache()


IAYOLO_COMMIT = 'c013a46914aaca5218afcd41becf349a35b3bd4b'
IAYOLO_SHA256 = 'e84c70c122d2bed3d5d9e4d9fb32b47d413fe9ea9f5996d41878ea70d4dc21e1'
IAYOLO_URL = f'https://raw.githubusercontent.com/wenyyu/Image-Adaptive-YOLO/{IAYOLO_COMMIT}/core/data_make.py'
FOG_LEVELS = ('light', 'dense')
C_BANDS = {'light': (0.70, 0.80), 'dense': (0.45, 0.55)}
ORIGINAL_BETAS = (0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14)
_upstream_renderer = None


def load_upstream_renderer(source):
    """Use the upstream numerical statements and replace its filesystem loop."""
    import ast
    from numba import jit

    if hashlib.sha256(source).hexdigest() != IAYOLO_SHA256:
        raise ValueError('SHA-256 mismatch for IA-YOLO core/data_make.py.')
    tree = ast.parse(source)
    original = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == 'parse_annotation')
    levels = next(node for node in original.body if isinstance(node, ast.For))
    kernel, *statements = levels.body
    if not isinstance(kernel, ast.FunctionDef) or kernel.name != 'AddHaz_loop':
        raise ValueError('The IA-YOLO fog generator function could not be identified.')
    # Compile this function once. The upstream pixel arithmetic is unchanged.
    kernel.decorator_list = []
    wrapper = ast.parse('def render(image, beta):\n    return img_f\n').body[0]
    numeric = statements[:-2]
    beta_assignment = next(node for node in numeric if isinstance(node, ast.Assign)
                           and any(isinstance(t, ast.Name) and t.id == 'beta' for t in node.targets))
    wrapper.body = [*(node for node in numeric if node is not beta_assignment), wrapper.body[0]]
    module = ast.fix_missing_locations(ast.Module(body=[kernel, wrapper], type_ignores=[]))
    scope = {'np': np, 'math': math}
    exec(compile(module, 'IA-YOLO/core/data_make.py', 'exec'), scope)
    scope[kernel.name] = jit(nopython=True, nogil=True)(scope[kernel.name])
    return scope['render']


def prepare_ref_fog(cfg):
    import urllib.request
    import cv2
    import numba

    global _upstream_renderer
    local = Path(cfg['LOCAL_ROOT'])
    output = Path(cfg['OUTPUT_ROOT'])/f'{OFFLINE_VARIANT}_inputs'
    output.mkdir(parents=True, exist_ok=True)
    upstream = output/'iayolo_data_make.py'
    if upstream.is_file():
        source = upstream.read_bytes()
    else:
        with urllib.request.urlopen(IAYOLO_URL, timeout=45) as response:
            source = response.read()
    _upstream_renderer = load_upstream_renderer(source)
    _upstream_renderer(np.zeros((8, 8, 3), dtype=np.uint8), 0.05)
    if not upstream.is_file():
        tmp = upstream.with_suffix('.part')
        tmp.write_bytes(source)
        os.replace(tmp, upstream)

    val = read_json(local/'annotations/val_clean.json')
    levels = shared_val_levels(Path(cfg['DATA_ROOT']), val)
    recipe = {
        'commit': IAYOLO_COMMIT, 'script_sha256': IAYOLO_SHA256, 'airlight': 0.5,
        'recipe_version': 'controlled-c-v1',
        'target_c_bands': {k:list(v) for k,v in C_BANDS.items()},
        'target_sampler': 'S1 seeded uniform, 0.003 margin inside each band',
        'beta_rule': 'Prefer IA-YOLO range 0.05 to 0.14, expand if needed to reach the c target',
        'validation_seed': cfg['FOG_DATA_SEED'], 'validation_levels': {
            str(i):level for i,level in sorted(levels.items())
        },
        'opencv': cv2.__version__, 'numpy': np.__version__, 'numba': numba.__version__,
    }
    recipe_path = output/'generation_recipe.json'
    if recipe_path.exists() and read_json(recipe_path) != recipe:
        raise ValueError(f'The fog configuration or rendering dependencies differ from the saved run. See {recipe_path}.')
    if not recipe_path.exists():
        write_json(recipe_path, recipe)
    plan = {'input_sha256': sha256(recipe_path), 'iayolo_commit': IAYOLO_COMMIT}
    plan['validation_annotation_sha256'] = prepare_fog_validation(cfg, val, levels, plan, output)
    plan['validation_manifest_sha256'] = sha256(output/'validation_fog_manifest.csv')
    return plan


def target_c(seed, image_id, level):
    low, high = C_BANDS[level]
    rng = np.random.default_rng(np.random.SeedSequence([seed, image_id, FOG_LEVELS.index(level) + 1]))
    return float(rng.uniform(low + 0.003, high - 0.003))


def ref_fog(clean, level, seed, image_id):
    """Tune beta with the IA-YOLO depth map and check the exact uint8 output."""
    clean_std = luminance_std(clean)
    if clean_std <= 0:
        raise ValueError(f'VOC ID {image_id}: The source grayscale standard deviation is zero, so c is undefined.')

    low, high = C_BANDS[level]
    target = target_c(seed, image_id, level)
    height, width = clean.shape[:2]
    y, x = np.ogrid[:height, :width]
    # Same distance from image center and scale as IA-YOLO AddHaz_loop.
    depth = math.sqrt(max(height, width)) - 0.04 * np.sqrt(
        (y - height // 2)**2 + (x - width // 2)**2
    )
    scaled = clean / 255.0
    cache = {}

    def measure(beta):
        if beta not in cache:
            transmission = np.exp(-beta * depth)[..., None]
            haze = np.clip((scaled * transmission + 0.5 * (1 - transmission)) * 255, 0, 255)
            cache[beta] = luminance_std(haze.astype(np.uint8)) / clean_std
        return cache[beta]

    def search(candidates):
        for beta in candidates:
            measure(float(beta))
        points = sorted(cache)
        intervals = [
            (left, right) for left, right in zip(points, points[1:])
            if (cache[left] - target) * (cache[right] - target) < 0
        ]
        for left, right in intervals:
            left_error = cache[left] - target
            for _ in range(22):
                middle = (left + right) / 2
                error = measure(middle) - target
                if abs(error) <= 0.0015:
                    break
                if error * left_error > 0:
                    left, left_error = middle, error
                else:
                    right = middle
            if abs(error) <= 0.0015:
                break

    def verified_candidates():
        eligible = [b for b, value in cache.items() if low <= value <= high]
        for beta in sorted(eligible, key=lambda b: (abs(cache[b] - target), b)):
            haze = _upstream_renderer(clean, beta)
            measured = luminance_std(haze) / clean_std
            if low <= measured <= high:
                return haze, beta, measured, target
        return None

    search(ORIGINAL_BETAS)
    selected = verified_candidates()
    if selected is not None and abs(selected[2] - target) <= 0.003:
        return selected

    if depth.min() > 0:
        limit = max(0.14, min(64.0, 16.0 / float(depth.min())))
        search([0.0, limit])
    else:
        # Some unusually large input dimensions make the original pseudo-depth
        # non-positive near the borders. Cap magnitude without changing depth.
        limit = max(0.14, min(64.0, 16.0 / max(float(np.abs(depth).max()), 1e-6)))
        search([0.0, *np.geomspace(1e-5, limit, 26)])

    selected = verified_candidates()
    if selected is None:
        raise ValueError(
            f'VOC ID {image_id}/{level}: no beta achieves c in [{low}, {high}] '
            f'with A=0.5 and IA-YOLO pseudo-depth. Observed c range: '
            f'{min(cache.values()):.5f}–{max(cache.values()):.5f}.'
        )
    return selected


def contrast_summary(rows):
    summary = {}
    for level, (low, high) in C_BANDS.items():
        subset = [row for row in rows if row['level'] == level]
        values = [row['contrast_ratio'] for row in subset]
        if not values or any(not low <= value <= high for value in values):
            raise ValueError(f'The manifest contains a {level} image with missing c or c outside [{low}, {high}].')
        summary[level] = {
            'target_band': [low, high], 'images': len(values),
            'min_c': min(values), 'median_c': float(np.median(values)), 'max_c': max(values),
            'beta_outside_original': sum(not 0.05 <= row['beta'] <= 0.14 for row in subset),
        }
    return summary


def read_bgr(path):
    import cv2

    image = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f'Unable to read image {path}')
    return image


def luminance_std(image):
    import cv2

    return float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).std())


def shared_val_levels(root, val):
    lookup = {int(im['id']): im['file_name'] for im in val['images']}
    levels = {}
    with (root/'manifests/PA_haze_generation_jobs.csv').open(encoding='utf-8-sig', newline='') as f:
        for row in csv.DictReader(f):
            if row['split'] == 'val_clean':
                ident = int(row['image_id'])
                if ident in levels or lookup.get(ident) != row['clean_path']:
                    raise ValueError(f'Invalid or duplicate P-A validation manifest ID: {ident}')
                levels[ident] = row['level']
    if set(levels) != set(lookup) or Counter(levels.values()) != {'light': 1367, 'dense': 1367}:
        raise ValueError('The shared P-A validation list must have 1,367 light and 1,367 dense fog images.')
    return levels


def prepare_fog_validation(cfg, val, levels, plan, output):
    import cv2

    local = Path(cfg['LOCAL_ROOT'])
    image_root = local/'images'
    val_aug = copy.deepcopy(val)
    settings = {'recipe': plan['input_sha256'],
                'clean_validation': sha256(local/'annotations/val_clean.json')}
    plan_key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:16]
    receipt = local/f'val_fog_{plan_key}.json'
    records = read_json(receipt) if receipt.is_file() else []
    if len(records) == len(val_aug['images']) and all(
        (image_root/r['hazy_path_in_local_cache']).is_file() and
        (image_root/r['hazy_path_in_local_cache']).stat().st_size == r['bytes'] and
        sha256(image_root/r['hazy_path_in_local_cache']) == r['sha256']
        for r in records
    ):
        paths = {r['image_id']: r['hazy_path_in_local_cache'] for r in records}
        for im in val_aug['images']:
            im['file_name'] = paths[im['id']]
        write_json(local/'annotations/val_hazy.json', val_aug)
        write_csv(output/'validation_fog_manifest.csv', records)
        write_json(output/'validation_contrast_summary.json', contrast_summary(records))
        print('Reusing foggy validation images from cache.')
        return sha256(local/'annotations/val_hazy.json')
    records = []
    for im in tqdm(val_aug['images'], desc='Preparing the fixed foggy VOC validation split'):
        ident = int(im['id'])
        level = levels[ident]
        source_name = safe_relative(im['file_name'])
        name = f'S1_ref_val/{plan_key}/{ident}.png'
        destination = image_root/name
        clean = read_bgr(image_root/source_name)
        if clean.shape[:2] != (im['height'], im['width']):
            raise ValueError(f'Unexpected image size for VOC validation ID {ident}: {source_name}')
        fog_seed = cfg['FOG_DATA_SEED']
        hazy, beta, measured, target = ref_fog(clean, level, fog_seed, ident)
        destination.parent.mkdir(parents=True, exist_ok=True)
        tmp = destination.with_suffix('.part.png')
        ok, payload = cv2.imencode('.png', hazy)
        if not ok:
            raise OSError(f'Unable to encode {tmp}')
        tmp.write_bytes(payload.tobytes())
        os.replace(tmp, destination)
        im['file_name'] = name
        records.append({'image_id': ident, 'clean_path': source_name, 'hazy_path_in_local_cache': name,
                        'level': level, 'fog_seed': fog_seed, 'beta': beta,
                        'contrast_ratio': measured, 'target_c': target, 'airlight': 0.5,
                        'bytes': destination.stat().st_size, 'sha256': sha256(destination)})
    write_json(local/'annotations/val_hazy.json', val_aug)
    write_json(receipt, records)
    write_csv(output/'validation_fog_manifest.csv', records)
    write_json(output/'validation_contrast_summary.json', contrast_summary(records))
    return sha256(local/'annotations/val_hazy.json')


def worker_context():
    return mp.get_context('spawn' if os.name == 'nt' else 'fork')


class LocalCOCO(COCODataset):
    def load_image(self, index):
        # Use byte decoding for Windows paths containing non-ASCII characters.
        path = Path(self.data_dir) / self.name / self.annotations[index][3]
        return read_bgr(path)


class FixedFogCOCO(LocalCOCO):
    def start_fog_epoch(self, cfg, seed, epoch):
        self.fixed_fog_root = Path(cfg['OFFLINE_ASSETS']['local_dir'])
        self.fog_epoch_seed = (seed, epoch)
        self.fog_slot = None
        self.fog_counts = worker_context().RawArray('q', 3*(cfg['NUM_WORKERS']+1))

    def load_image(self, index):
        import torch

        if self.fog_slot is None:
            worker = torch.utils.data.get_worker_info()
            self.fog_slot = 0 if worker is None else worker.id+1
            seed, epoch = self.fog_epoch_seed
            seq = np.random.SeedSequence([seed, epoch, self.fog_slot])
            streams = seq.spawn(3)
            self.fog_rng = np.random.default_rng(streams[0])
        choice = int(self.fog_rng.integers(3))
        self.fog_counts[3*self.fog_slot+choice] += 1
        if choice:
            return read_bgr(self.fixed_fog_root / FOG_LEVELS[choice-1] / f'{self.ids[index]}.png')
        return super().load_image(index)

    def fog_epoch_counts(self):
        counts = np.asarray(self.fog_counts[:], dtype=np.int64).reshape(-1, 3).sum(axis=0)
        return dict(zip(('clean_reads', 'light_reads', 'dense_reads'), map(int, counts)))


OFFLINE_VARIANT = 'S1-ref-controlled-c'
SHARD_SIZE = 128


def render_fog_pair(job, cfg):
    import cv2

    image_root = Path(cfg['LOCAL_ROOT']) / 'images'
    ident, clean_path = int(job['id']), safe_relative(job['file_name'])
    payload = (image_root / clean_path).read_bytes()
    clean = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
    if clean is None or clean.shape[:2] != (job['height'], job['width']):
        raise ValueError(f'Invalid source image or image size for ID {ident}: {clean_path}')
    clean_sha = hashlib.sha256(payload).hexdigest()
    result = []
    for level in FOG_LEVELS:
        seed = cfg['OFFLINE_FOG_SEED']
        hazy, beta, measured, target = ref_fog(clean, level, seed, ident)
        ok, png = cv2.imencode('.png', hazy, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise OSError(f'Unable to encode image {ident}/{level}.')
        image = png.tobytes()
        result.append(({
            'image_id': ident, 'level': level, 'clean_path': clean_path,
            'clean_sha256': clean_sha, 'hazy_path': f'{level}/{ident}.png',
            'seed': seed, 'beta': beta, 'contrast_ratio': measured, 'target_c': target,
            'bytes': len(image), 'sha256': hashlib.sha256(image).hexdigest(),
        }, image))
    return result


def unpack_fog_shard(archive, local, jobs, recipe_id):
    import zipfile

    expected = {(int(job['id']), level): safe_relative(job['file_name'])
                for job in jobs for level in FOG_LEVELS}
    with zipfile.ZipFile(archive) as bundle:
        index = json.loads(bundle.read('manifest.json'))
        rows = index['rows']
        actual = {(r['image_id'], r['level']): r['clean_path'] for r in rows}
        if index['recipe_id'] != recipe_id or len(rows) != len(expected) or actual != expected:
            raise ValueError(f'The shard does not match the configuration or image list: {archive.name}')
        for row in rows:
            name = f"{row['level']}/{row['image_id']}.png"
            if row['hazy_path'] != name:
                raise ValueError(f'PNG path mismatch: {name}')
            dst = local / name
            if dst.is_file() and dst.stat().st_size == row['bytes'] and sha256(dst) == row['sha256']:
                continue
            data = bundle.read(name)
            if len(data) != row['bytes'] or hashlib.sha256(data).hexdigest() != row['sha256']:
                raise ValueError(f'Corrupt PNG: {name}')
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix('.part')
            tmp.write_bytes(data)
            os.replace(tmp, dst)
    return rows


def prepare_offline_assets(cfg, expected_images=8111):
    import numba
    import cv2
    import zipfile

    root = Path(cfg['LOCAL_ROOT'])
    train_json = root / 'annotations/train_clean.json'
    jobs = sorted(read_json(train_json)['images'], key=lambda row: int(row['id']))
    if len(jobs) != expected_images or len({int(row['id']) for row in jobs}) != len(jobs):
        raise ValueError(f'Expected exactly {expected_images} unique VOC training IDs.')
    inputs = Path(cfg['OUTPUT_ROOT']) / f'{OFFLINE_VARIANT}_inputs'
    settings = {
        'recipe_version': 1, 'train_annotation_sha256': sha256(train_json),
        'fog_plan': cfg['FOG_PLAN'], 'seed': cfg['OFFLINE_FOG_SEED'],
        'numba': numba.__version__, 'opencv': cv2.__version__, 'numpy': np.__version__,
        'shard_size': SHARD_SIZE,
    }
    # An existing archive set is authoritative across local sessions.
    frozen = inputs / 'train_fog_settings.json'
    renderer = ('numba', 'opencv', 'numpy')
    compare = lambda info: {k: v for k, v in info.items() if k not in renderer}
    if frozen.is_file():
        old = read_json(frozen)
        if compare(old) != compare(settings):
            raise ValueError('The renderer configuration differs from the saved assets. Use the original seed and configuration.')
    else:
        old = settings
        write_json(frozen, old)
    recipe_id = sha256(frozen)
    drive_cache = inputs / 'train_fog_archives' / recipe_id[:16]
    local = root / 'train_fog_fixed' / recipe_id[:16]
    local.mkdir(parents=True, exist_ok=True)
    rows = []
    groups = [jobs[i:i+SHARD_SIZE] for i in range(0, len(jobs), SHARD_SIZE)]
    for index, group in enumerate(tqdm(groups, desc='Sharding S1-ref training PNGs')):
        archive = drive_cache / f'{index:04}.zip'
        receipt = archive.with_suffix('.json')
        stage = local / f'{index:04}.zip'
        if receipt.is_file():
            saved = read_json(receipt)
            if saved['recipe_id'] != recipe_id or not archive.is_file():
                raise ValueError(f'A recorded shard is missing or has a different configuration: {archive}')
            local_index = local / f'{index:04}_verified.json'
            if local_index.is_file():
                cached = read_json(local_index)
                if (cached['archive_sha256'] == saved['sha256']
                        and len(cached['rows']) == 2*len(group)
                        and all((local/r['hazy_path']).is_file()
                                and sha256(local/r['hazy_path']) == r['sha256'] for r in cached['rows'])):
                    rows.extend(cached['rows'])
                    continue
            shutil.copyfile(archive, stage)
            if sha256(stage) != saved['sha256']:
                raise OSError(f'Local shard checksum mismatch: {archive}')
        elif archive.is_file():
            # Recover a completed upload interrupted before writing its receipt.
            shutil.copyfile(archive, stage)
            unpack_fog_shard(stage, local, group, recipe_id)
            write_json(receipt, {'recipe_id': recipe_id, 'sha256': sha256(stage)})
        else:
            if any(old[key] != settings[key] for key in renderer):
                raise RuntimeError(f'Use the dependency versions in {frozen} to generate missing shards.')
            with zipfile.ZipFile(stage, 'w', compression=zipfile.ZIP_STORED) as bundle:
                with ThreadPoolExecutor(max_workers=cfg['FOG_BUILD_WORKERS']) as pool:
                    pairs = pool.map(lambda job: render_fog_pair(job, cfg), group)
                    batch_rows = []
                    for pair in pairs:
                        for row, png in pair:
                            bundle.writestr(row['hazy_path'], png)
                            batch_rows.append(row)
                bundle.writestr('manifest.json', json.dumps({'recipe_id': recipe_id, 'rows': batch_rows}))
            record = verified_copy(stage, archive)
            write_json(receipt, {'recipe_id': recipe_id, 'sha256': record['sha256']})
        verified = unpack_fog_shard(stage, local, group, recipe_id)
        write_json(local / f'{index:04}_verified.json',
                   {'archive_sha256': read_json(receipt)['sha256'], 'rows': verified})
        rows.extend(verified)
        stage.unlink()
    # Check that the clean input for every fixed pair still matches the archived render.
    for row in tqdm(rows[::2], desc='Checking source images against the manifest'):
        if sha256(root/'images'/row['clean_path']) != row['clean_sha256']:
            raise ValueError(f"Source image ID {row['image_id']} differs from the one used to generate fog.")
    manifest = inputs / 'train_fog_manifest.csv'
    summary = contrast_summary(rows)
    write_csv(manifest, rows)
    write_json(inputs/'train_contrast_summary.json', summary)
    for level, info in summary.items():
        print(f"{level}: {info['images']} PNG · c={info['min_c']:.4f}–{info['max_c']:.4f} · "
              f"{info['beta_outside_original']} images use beta outside [0.05, 0.14]")
    print(f'Prepared {len(rows)} fixed PNGs for the data loader at {local}.')
    return {'recipe_sha256': recipe_id, 'manifest_sha256': sha256(manifest), 'local_dir': str(local)}


def prepare_rtts_test(cfg, expected=4322):
    """Repair path collisions in a local evaluation view using the original archive."""
    import io
    import zipfile
    from xml.etree import ElementTree as ET

    root = Path(cfg['DATA_ROOT']).resolve()
    local = Path(cfg['LOCAL_ROOT'])
    protocol_path = root/'protocols/PA/test_RTTS.json'
    source_path = root/'RTTS/annotations/all.json'
    protocol, source = read_json(protocol_path), read_json(source_path)
    for data in (protocol, source):
        ids = [image['id'] for image in data['images']]
        if len(ids) != expected or len(set(ids)) != expected:
            raise ValueError(f'RTTS must contain exactly {expected} unique image IDs.')
    original_paths = {image['id']: safe_relative(image['file_name']) for image in protocol['images']}
    groups = defaultdict(list)
    for image in protocol['images']:
        path = original_paths[image['id']]
        if not path.startswith('RTTS/') or image.get('source', 'RTTS') != 'RTTS':
            raise ValueError(f'Unexpected RTTS source: {path}')
        groups[path].append(image['id'])
    collisions = {path: ids for path, ids in groups.items() if len(ids) > 1}
    if not collisions:
        view = validate_coco(evaluation_view(validate_coco(protocol, expected, 'RTTS'), source), expected, 'RTTS')
        stage_images(cfg, view['images'])
        return view, []

    view = evaluation_view(protocol, source)
    source_by_id = {image['id']: image for image in source['images']}
    by_id = {image['id']: image for image in view['images']}
    annotations = defaultdict(list)
    for ann in view['annotations']:
        annotations[ann['image_id']].append(ann)
    next_ann_id = max((ann['id'] for ann in view['annotations']), default=0) + 1

    archive = Path(cfg['RTTS_ARCHIVE'])
    if not archive.is_file():
        raise FileNotFoundError(
            f'Found {len(collisions)} duplicate paths. The original RTTS.zip is required at {archive}. '
            'Set RTTS_ARCHIVE to the location of the archive.'
        )
    audit = []
    affected = {ident for ids in collisions.values() for ident in ids}
    with zipfile.ZipFile(archive) as bundle:
        xml_by_stem = defaultdict(list)
        image_by_stem = defaultdict(list)
        for member in bundle.infolist():
            path = PurePosixPath(member.filename)
            if member.is_dir() or '__MACOSX' in path.parts or path.name.startswith('.'):
                continue
            if path.suffix.lower() == '.xml':
                xml_by_stem[path.stem].append(member)
            elif path.suffix.lower() in {'.png', '.jpg', '.jpeg', '.bmp', '.webp'}:
                image_by_stem[path.stem].append(member)
        if len(xml_by_stem) != expected or sum(map(len, xml_by_stem.values())) != expected:
            raise ValueError(f'The RTTS archive must contain exactly {expected} uniquely named XML files.')
        keys = [str(source_by_id[ident]['source_key']) for ident in by_id]
        if len(set(keys)) != expected or set(keys) != set(xml_by_stem):
            raise ValueError('The XML list in RTTS.zip differs from the normalized RTTS list.')
        # Prefer the image that has the same stem as the source XML, rather than the XML filename field.
        for ident in sorted(affected):
            image = by_id[ident]
            stem = str(source_by_id[ident]['source_key'])
            xml_member = xml_by_stem[stem][0]
            xml_bytes = bundle.read(xml_member)
            stored_xml = root/'RTTS/original_annotations'/PurePosixPath(xml_member.filename).name
            if stored_xml.is_file() and stored_xml.read_bytes() != xml_bytes:
                raise ValueError(f'The dataset XML differs from the XML in RTTS.zip: {stem}')
            xml = ET.fromstring(xml_bytes)
            members = image_by_stem.get(stem, [])
            if len(members) != 1:
                raise ValueError(f'Expected one source image matching XML stem {stem}. Found {len(members)} in RTTS.zip.')
            original = members[0]
            payload = bundle.read(original)
            with Image.open(io.BytesIO(payload)) as decoded:
                width, height = decoded.size
                decoded.verify()

            basename = PurePosixPath(original.filename).name
            name = f'RTTS/eval_repaired/{ident}/{basename}'
            destination = local/'images'/name
            destination.parent.mkdir(parents=True, exist_ok=True)
            image_hash = hashlib.sha256(payload).hexdigest()
            if not destination.is_file() or sha256(destination) != image_hash:
                tmp = destination.with_suffix(destination.suffix+'.part')
                tmp.write_bytes(payload)
                os.replace(tmp, destination)

            mapping = {label: i+1 for i, label in enumerate(CLASS_NAMES)}
            mapping['motorcycle'] = mapping['motorbike']
            prior = {str(a['source_object_id']): a for a in annotations[ident]}
            repaired = []
            clipped = rejected = 0
            for index, obj in enumerate(xml.findall('object')):
                label = obj.findtext('name', '').strip().lower()
                if label not in mapping:
                    continue
                box = obj.find('bndbox')
                if box is None:
                    raise ValueError(f'XML is missing bndbox: {stem}, object {index}')
                x1, y1, x2, y2 = (float(box.findtext(k)) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
                raw = [x1-1, y1-1, x2-x1+1, y2-y1+1]
                x, y, w, h = raw
                x_end, y_end = min(width, x+w), min(height, y+h)
                x, y = max(0, x), max(0, y)
                if not all(map(math.isfinite, raw)) or min(w, h) <= 0 or x_end <= x or y_end <= y:
                    rejected += 1
                    continue
                bbox = [x, y, x_end-x, y_end-y]
                attrs = {k: obj.findtext(k) for k in ('truncated', 'occluded', 'pose') if obj.find(k) is not None}
                if bbox != raw:
                    attrs.update(original_bbox_xywh=raw, bbox_clipped=True)
                    clipped += 1
                old_ann = prior.get(str(index))
                ann_id = old_ann['id'] if old_ann is not None else next_ann_id
                if old_ann is None:
                    next_ann_id += 1
                repaired.append({
                    'id': ann_id, 'image_id': ident, 'category_id': mapping[label],
                    'bbox': bbox, 'area': bbox[2]*bbox[3], 'iscrowd': 0,
                    'difficult': int(obj.findtext('difficult', '0')), 'source_label': label,
                    'source_object_id': str(index), 'source_attributes': attrs,
                })
            old_name = original_paths[ident]
            image.update(file_name=name,
                         original_file_name=basename, width=width, height=height)
            audit.append({
                'image_id': ident, 'source_key': stem, 'old_file_name': old_name,
                'xml_filename_field': xml.findtext('filename'), 'archive_image': original.filename,
                'eval_file_name': image['file_name'], 'image_sha256': image_hash,
                'old_size': [source_by_id[ident]['width'], source_by_id[ident]['height']],
                'new_size': [width, height], 'old_boxes': len(annotations[ident]),
                'new_boxes': len(repaired), 'clipped_target_boxes': clipped,
                'rejected_target_boxes': rejected,
            })
            annotations[ident] = repaired

    view['annotations'] = [ann for image in view['images'] for ann in annotations[image['id']]]
    validate_coco(view, expected, 'RTTS')
    stage_images(cfg, [image for image in view['images'] if image['id'] not in affected])
    return view, audit