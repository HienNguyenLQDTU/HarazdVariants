"""Sinh anh suong S2: ASM khong dong nhat (MCBM) + A co mau + suy giam cam bien.

  I = J*t + A*(1-t),  t = exp(-beta * m(x) * d(x))
  beta = 3.912 / V  (lay mau beta nhu S1 cua Duc; V ghi vao manifest)
  m    = ban do MCBM (HazeFlow) co gian ve kich thuoc anh, chia cho trung binh
  d    = do sau metric (m) tu Metric3D v2
  A    = do sang nhu S1 + lech mau moi kenh
  sau do: mo Gauss, nhieu Gauss, nen JPEG (moi buoc bat voi xac suat 0.5)
c = std(xam anh suong da luu) / std(xam anh trong); ngoai khoang muc tieu thi
lay lai beta, toi da 5 lan.

Cach dung:
  python generate_s2.py --calibration            # 200 anh hieu chinh
  python generate_s2.py --splits train val       # toan bo
"""
import argparse
import csv
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("HARAZD_DATA", ROOT / "dataset"))
DEPTH_DIR = DATA_ROOT / "VOC_depth_m"
MCBM_DIR = DATA_ROOT / "MCBM"

SEED = 2026
S2_TAG = 2
LEVELS = {"light": (0.020, 0.045), "dense": (0.045, 0.160)}       # beta, nhu S1
BETA_MEAN, BETA_STD = 0.045, 0.02
A_MEAN, A_STD, A_LOW, A_HIGH = 0.8, 0.05, 0.7, 0.9
C_TARGET = {"light": (0.7038, 0.9713), "dense": (0.5940, 0.9467)}  # P10-P90 cua S1
MAX_ATTEMPTS = 5

# Chua duoc nhom chot - gia tri de xuat
A_TINT = 0.05                 # lech mau moi kenh, deu trong [-0.05, 0.05]
P_DEGRADE = 0.5
BLUR_SIGMA = (0.3, 1.5)
NOISE_SIGMA = (0.005, 0.02)   # tren thang 0-1
JPEG_DEGRADE_Q = (40, 90)
SAVE_QUALITY = 95


def truncated_normal(rng, mean, std, low, high):
    while True:
        value = float(rng.normal(mean, std))
        if low <= value <= high:
            return value


def s1_params(image_id):
    """Dung nhu fog_params trong notebook S1: cung A va beta voi S1."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, image_id]))
    airlight = truncated_normal(rng, A_MEAN, A_STD, A_LOW, A_HIGH)
    betas = {lv: truncated_normal(rng, BETA_MEAN, BETA_STD, lo, hi) for lv, (lo, hi) in LEVELS.items()}
    return airlight, betas


def image_params(image_id, n_maps):
    """Phan rieng cua S2, dung chung cho ca hai muc suong cua mot anh."""
    rng = np.random.default_rng(np.random.SeedSequence([SEED, image_id, S2_TAG]))
    return {
        "mcbm_id": int(rng.integers(n_maps)),
        "flip_h": bool(rng.integers(2)),
        "flip_v": bool(rng.integers(2)),
        "tint_bgr": rng.uniform(-A_TINT, A_TINT, size=3),
    }


def degrade_params(image_id, level_index):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, image_id, S2_TAG, level_index]))
    blur = float(rng.uniform(*BLUR_SIGMA)) if rng.random() < P_DEGRADE else 0.0
    noise = float(rng.uniform(*NOISE_SIGMA)) if rng.random() < P_DEGRADE else 0.0
    jpeg = int(rng.integers(JPEG_DEGRADE_Q[0], JPEG_DEGRADE_Q[1] + 1)) if rng.random() < P_DEGRADE else 0
    return blur, noise, jpeg, int(rng.integers(2**31))


def retry_beta(image_id, level_index, attempt, low, high):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, image_id, S2_TAG, level_index, attempt]))
    return truncated_normal(rng, BETA_MEAN, BETA_STD, low, high)


def luminance_std(image):
    return float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).std())


def load_density(mcbm_id, flip_h, flip_v, shape):
    m = cv2.imread(str(MCBM_DIR / f"{mcbm_id}.png"), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255.0
    if flip_h:
        m = m[:, ::-1]
    if flip_v:
        m = m[::-1]
    m = cv2.resize(np.ascontiguousarray(m), (shape[1], shape[0]), interpolation=cv2.INTER_LINEAR)
    return m / max(float(m.mean()), 1e-6)


def render(radiance, depth, density, beta, a_bgr, blur, noise, jpeg, noise_seed):
    t = np.exp(-beta * density * depth)[..., None]
    haze = radiance * t + a_bgr[None, None, :] * (1.0 - t)
    if blur > 0:
        haze = cv2.GaussianBlur(haze, (0, 0), blur)
    if noise > 0:
        haze = haze + np.random.default_rng(noise_seed).normal(0.0, noise, haze.shape).astype(np.float32)
    out = np.rint(np.clip(haze, 0.0, 1.0) * 255.0).astype(np.uint8)
    if jpeg > 0:
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, jpeg])
        out = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, SAVE_QUALITY])
    if not ok:
        raise RuntimeError("Khong ma hoa duoc JPEG")
    return buf, cv2.imdecode(buf, cv2.IMREAD_COLOR)


def distance_to_range(c, low, high):
    return 0.0 if low <= c <= high else min(abs(c - low), abs(c - high))


def process(row, split, out_root, n_maps, writer):
    image_id = int(row["id"])
    clean = cv2.imdecode(np.fromfile(str(DATA_ROOT / row["file_name"]), dtype=np.uint8), cv2.IMREAD_COLOR)
    shape = (int(row["height"]), int(row["width"]))
    if clean is None or clean.shape[:2] != shape:
        raise ValueError("Anh loi: " + row["file_name"])
    depth = np.load(DEPTH_DIR / f"{image_id}.npy", allow_pickle=False)
    if depth.shape != shape:
        raise ValueError(f"Do sau sai kich thuoc: {image_id}")
    radiance = clean.astype(np.float32) / 255.0
    clean_std = luminance_std(clean)

    airlight, betas = s1_params(image_id)
    ip = image_params(image_id, n_maps)
    a_bgr = np.clip(airlight + ip["tint_bgr"], 0.0, 1.0).astype(np.float32)
    density = load_density(ip["mcbm_id"], ip["flip_h"], ip["flip_v"], shape)
    rel = Path(row["file_name"]).relative_to("VOC/images")

    for level_index, (level, (low, high)) in enumerate(LEVELS.items()):
        blur, noise, jpeg, noise_seed = degrade_params(image_id, level_index)
        c_low, c_high = C_TARGET[level]
        best = None
        tries = 0
        for attempt in range(MAX_ATTEMPTS):
            tries += 1
            beta = betas[level] if attempt == 0 else retry_beta(image_id, level_index, attempt, low, high)
            buf, saved = render(radiance, depth, density, beta, a_bgr, blur, noise, jpeg, noise_seed)
            c = luminance_std(saved) / clean_std if clean_std > 0 else float("nan")
            dist = distance_to_range(c, c_low, c_high) if np.isfinite(c) else float("inf")
            if best is None or dist < best[0]:
                best = (dist, beta, c, buf, attempt)
            if dist == 0.0:
                break
        dist, beta, c, buf, used = best
        out = out_root / level / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_suffix(".jpg.part")
        temp.write_bytes(buf.tobytes())
        os.replace(temp, out)
        writer.writerow({
            "image_id": image_id, "split": split, "version": level,
            "path": out.relative_to(DATA_ROOT).as_posix(), "clean_path": row["file_name"],
            "V_m": round(3.912 / beta, 3), "beta": round(beta, 6),
            "A_b": round(float(a_bgr[0]), 4), "A_g": round(float(a_bgr[1]), 4), "A_r": round(float(a_bgr[2]), 4),
            "mcbm_id": ip["mcbm_id"], "flip_h": int(ip["flip_h"]), "flip_v": int(ip["flip_v"]),
            "blur_sigma": round(blur, 4), "noise_sigma": round(noise, 5), "jpeg_q": jpeg,
            "c": round(c, 6), "attempts": tries, "attempt_used": used, "in_range": int(dist == 0.0),
            "seed": SEED,
        })


FIELDS = ["image_id", "split", "version", "path", "clean_path", "V_m", "beta", "A_b", "A_g", "A_r",
          "mcbm_id", "flip_h", "flip_v", "blur_sigma", "noise_sigma", "jpeg_q",
          "c", "attempts", "attempt_used", "in_range", "seed"]


def settings():
    return {
        "seed": SEED, "levels_beta": LEVELS, "beta_mean": BETA_MEAN, "beta_std": BETA_STD,
        "airlight": [A_MEAN, A_STD, A_LOW, A_HIGH], "airlight_tint": A_TINT,
        "c_target": C_TARGET, "max_attempts": MAX_ATTEMPTS,
        "density": "MCBM / mean, co gian song tuyen tinh, lat ngau nhien",
        "p_degrade": P_DEGRADE, "blur_sigma": BLUR_SIGMA, "noise_sigma": NOISE_SIGMA,
        "jpeg_degrade_quality": JPEG_DEGRADE_Q, "save_format": "jpg", "save_quality": SAVE_QUALITY,
        "depth": "Metric3D v2 ViT-Small, FOV ngang 60 do, 0-300 m",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibration", action="store_true")
    ap.add_argument("--splits", nargs="*", default=[])
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    n_maps = len(list(MCBM_DIR.glob("*.png")))
    if n_maps == 0:
        raise RuntimeError("Chua co ban do MCBM, chay make_mcbm.py truoc.")

    def images(name):
        return json.loads((DATA_ROOT / "protocols" / "PA" / name).read_text(encoding="utf-8"))["images"]

    jobs = []
    if args.calibration:
        ids = set(json.loads((DATA_ROOT / "protocols" / "PA" / "calibration_train_200.json")
                             .read_text(encoding="utf-8"))["image_ids"])
        jobs.append(("train", [r for r in images("train_clean.json") if int(r["id"]) in ids]))
        out_root = DATA_ROOT / "S2_calibration"
    else:
        for split in args.splits:
            jobs.append((split, images({"train": "train_clean.json", "val": "val_clean.json"}[split])))
        out_root = DATA_ROOT / "S2"
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "settings.json").write_text(json.dumps(settings(), indent=2), encoding="utf-8")
    t0 = time.time()
    with open(out_root / "manifest.csv.part", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for split, rows in jobs:
            if args.limit:
                rows = rows[:args.limit]
            for i, row in enumerate(rows, 1):
                process(row, split, out_root, n_maps, writer)
                if i % 500 == 0 or i == len(rows):
                    print(f"[{split}] {i}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    os.replace(out_root / "manifest.csv.part", out_root / "manifest.csv")
    print("DONE", out_root, flush=True)


if __name__ == "__main__":
    main()
