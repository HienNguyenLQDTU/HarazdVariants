"""Tinh do sau metric (met) cho anh VOC P-A bang Metric3D v2 ViT-Small.

Ham metric_depth giu dung theo notebook S1 cua Duc
(Paper1_S1_Calibration_Metric3Dv2_PA_Drive.ipynb): cung commit Metric3D,
cung checkpoint, cung INPUT_SIZE, cung FOV ngang 60 do, clamp 0-300 m.

Cach dung:
  python compute_depth.py --verify          # so voi 200 file cua Duc
  python compute_depth.py --splits train val  # chay toan bo, tu bo qua file da co
"""
import argparse
import io
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.functional import interpolate

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("HARAZD_DATA", ROOT / "dataset"))
REPO = Path(os.environ.get("METRIC3D_REPO", ROOT / "third_party" / "Metric3D"))
WEIGHTS = DATA_ROOT / "_model" / "metric_depth_vit_small_800k.pth"
OUT_DIR = DATA_ROOT / "VOC_depth_m"
REF_DIR = DATA_ROOT / "S1_calibration" / "depth_m"

HORIZONTAL_FOV_DEG = 60.0
INPUT_SIZE = (616, 1064)
RGB_MEAN = (123.675, 116.28, 103.53)
RGB_STD = (58.395, 57.12, 57.375)


def load_model():
    if not torch.cuda.is_available():
        raise RuntimeError("Khong co GPU CUDA.")
    model = torch.hub.load(str(REPO), "metric3d_vit_small", source="local", pretrain=False)
    state = torch.load(WEIGHTS, map_location="cpu", weights_only=True)["model_state_dict"]
    loaded = model.load_state_dict(state, strict=False)
    missing = set(loaded.missing_keys) - {"depth_model.encoder.mask_token"}
    if missing or loaded.unexpected_keys:
        raise RuntimeError(f"Checkpoint khong khop Metric3D: {loaded}")
    return model.to("cuda").eval()


def metric_depth(model, clean, fov):
    h, w = clean.shape[:2]
    target_h, target_w = INPUT_SIZE
    scale = min(target_h / h, target_w / w)
    rh, rw = max(1, int(h * scale)), max(1, int(w * scale))
    top, left = (target_h - rh) // 2, (target_w - rw) // 2
    rgb = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (rw, rh), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.copyMakeBorder(
        rgb, top, target_h - rh - top, left, target_w - rw - left,
        cv2.BORDER_CONSTANT, value=RGB_MEAN,
    )
    rgb = rgb.astype(np.float32)
    rgb = (rgb - np.asarray(RGB_MEAN, dtype=np.float32)) / np.asarray(RGB_STD, dtype=np.float32)
    tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]))
    tensor = tensor.to(next(model.parameters()).device)
    with torch.inference_mode():
        depth, _, _ = model.inference({"input": tensor})
        if tuple(depth.shape) != (1, 1, target_h, target_w):
            raise ValueError(f"Kich thuoc depth bat ngo: {tuple(depth.shape)}")
        depth = depth[..., top:top + rh, left:left + rw]
        depth = interpolate(depth, size=(h, w), mode="bilinear", align_corners=False)[0, 0]
        focal = w / (2 * math.tan(math.radians(fov) / 2))
        depth = depth.float() * (focal * scale / 1000.0)
        if not torch.isfinite(depth).all().item():
            raise ValueError("Metric3D tra ve do sau khong huu han.")
        return depth.clamp(0, 300).cpu().numpy()


def valid_depth(depth, shape):
    return (
        depth.shape == shape and depth.dtype == np.float32
        and np.isfinite(depth).all() and depth.min() >= 0 and 0 < depth.max() <= 300
    )


def load_cached(path, shape):
    try:
        depth = np.load(path, allow_pickle=False)
    except (OSError, ValueError, EOFError):
        return None
    return depth if valid_depth(depth, shape) else None


def atomic_save(path, depth):
    path.parent.mkdir(parents=True, exist_ok=True)
    with io.BytesIO() as stream:
        np.save(stream, depth, allow_pickle=False)
        payload = stream.getvalue()
    temp = path.with_suffix(".npy.part")
    temp.write_bytes(payload)
    os.replace(temp, path)


def read_clean(row):
    path = DATA_ROOT / row["file_name"]
    clean = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    shape = (int(row["height"]), int(row["width"]))
    if clean is None or clean.shape[:2] != shape:
        raise ValueError(f"Anh loi hoac sai kich thuoc {shape}: {path}")
    return clean, shape


def load_rows(split):
    name = {"train": "train_clean.json", "val": "val_clean.json"}[split]
    data = json.loads((DATA_ROOT / "protocols" / "PA" / name).read_text(encoding="utf-8"))
    return data["images"]


def verify(model):
    by_id = {int(r["id"]): r for r in load_rows("train")}
    files = sorted(REF_DIR.glob("*.npy"))
    max_abs, rel_p99 = [], []
    for f in files:
        row = by_id[int(f.stem)]
        clean, _ = read_clean(row)
        mine = metric_depth(model, clean, HORIZONTAL_FOV_DEG)
        ref = np.load(f)
        diff = np.abs(mine - ref)
        max_abs.append(float(diff.max()))
        rel_p99.append(float(np.percentile(diff / np.maximum(ref, 1e-3), 99)))
    print(f"so voi {len(files)} file cua Duc")
    print("  sai lech tuyet doi lon nhat (m): median=%.5f  max=%.5f" % (np.median(max_abs), np.max(max_abs)))
    print("  sai lech tuong doi P99 moi anh : median=%.5f  max=%.5f" % (np.median(rel_p99), np.max(rel_p99)))


def run(model, splits, limit):
    for split in splits:
        rows = load_rows(split)
        if limit:
            rows = rows[:limit]
        done = reused = 0
        t0 = time.time()
        for i, row in enumerate(rows, 1):
            out = OUT_DIR / f"{int(row['id'])}.npy"
            shape = (int(row["height"]), int(row["width"]))
            if out.is_file() and load_cached(out, shape) is not None:
                reused += 1
            else:
                clean, shape = read_clean(row)
                depth = metric_depth(model, clean, HORIZONTAL_FOV_DEG)
                if not valid_depth(depth, shape):
                    raise ValueError(f"Do sau khong hop le: image_id={row['id']}")
                atomic_save(out, depth)
                done += 1
            if i % 500 == 0 or i == len(rows):
                el = time.time() - t0
                print(f"[{split}] {i}/{len(rows)}  moi={done} da_co={reused}  {el:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--splits", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    model = load_model()
    print("Metric3D v2 ViT-Small |", torch.cuda.get_device_name(), flush=True)
    if args.verify:
        verify(model)
    if args.splits:
        run(model, args.splits, args.limit)
