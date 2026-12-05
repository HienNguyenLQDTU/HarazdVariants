"""Sinh anh suong S3a: chuyen kieu Fourier (FDA) tu anh suong thuc URHI.

  amp_moi = (1 - lam) * amp_VOC + lam * amp_URHI   trong o vuong tan so thap
            (nua canh = r * min(cao, rong)) quanh tam pho; pha giu cua anh VOC.
c = std(xam anh da luu) / std(xam anh trong); ngoai khoang muc tieu thi thu lai
voi anh kieu va tham so khac, toi da 5 lan.

Cach dung:
  python generate_s3a.py --sweep                 # do lam, r tren 200 anh
  python generate_s3a.py --calibration           # sinh 200 anh hieu chinh
  python generate_s3a.py --splits train val      # toan bo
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
POOL_FILE = ROOT / "S3a_style_pool.json"   # URHI style images, built by build_style_pool.py

SEED = 2026
S3A_TAG = 3
C_TARGET = {"light": (0.7038, 0.9713), "dense": (0.5940, 0.9467)}  # P10-P90 cua S1
MAX_ATTEMPTS = 5
SAVE_QUALITY = 95
# Khoang lay mau deu cho tung muc - chon tu buoc do tham so
LEVELS = {
    "light": {"lam": (0.25, 0.5), "r": (0.01, 0.03)},
    "dense": {"lam": (0.5, 0.9), "r": (0.01, 0.03)},
}


def read_bgr(rel):
    return cv2.imdecode(np.fromfile(str(DATA_ROOT / rel), dtype=np.uint8), cv2.IMREAD_COLOR)


def luminance_std(image):
    return float(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).std())


def spectrum(image):
    f = np.fft.fftshift(np.fft.fft2(image.astype(np.float32), axes=(0, 1)), axes=(0, 1))
    return np.abs(f), np.angle(f)


def fda(clean_amp, clean_phase, style_amp, lam, r):
    h, w = clean_amp.shape[:2]
    b = max(1, int(np.floor(min(h, w) * r)))
    ch, cw = h // 2, w // 2
    amp = clean_amp.copy()
    box = (slice(ch - b, ch + b + 1), slice(cw - b, cw + b + 1))
    amp[box] = (1.0 - lam) * clean_amp[box] + lam * style_amp[box]
    f = np.fft.ifftshift(amp * np.exp(1j * clean_phase), axes=(0, 1))
    out = np.real(np.fft.ifft2(f, axes=(0, 1)))
    return np.rint(np.clip(out, 0, 255)).astype(np.uint8)


def encode(image):
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, SAVE_QUALITY])
    if not ok:
        raise RuntimeError("Khong ma hoa duoc JPEG")
    return buf, cv2.imdecode(buf, cv2.IMREAD_COLOR)


def style_amp(pool, index, shape, cache):
    if index not in cache:
        style = read_bgr(pool[index])
        style = cv2.resize(style, (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
        cache[index] = spectrum(style)[0]
    return cache[index]


def base_style(image_id, n):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, image_id, S3A_TAG]))
    return int(rng.integers(n))


def attempt_params(image_id, level_index, attempt, level, n, base):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, image_id, S3A_TAG, level_index, attempt]))
    lam = float(rng.uniform(*LEVELS[level]["lam"]))
    r = float(rng.uniform(*LEVELS[level]["r"]))
    style = base if attempt == 0 else int(rng.integers(n))
    return lam, r, style


def distance_to_range(c, low, high):
    return 0.0 if low <= c <= high else min(abs(c - low), abs(c - high))


def load_clean(row):
    clean = read_bgr(row["file_name"])
    shape = (int(row["height"]), int(row["width"]))
    if clean is None or clean.shape[:2] != shape:
        raise ValueError("Anh loi: " + row["file_name"])
    return clean, shape


def process(row, split, out_root, pool, writer):
    image_id = int(row["id"])
    clean, shape = load_clean(row)
    clean_std = luminance_std(clean)
    amp, phase = spectrum(clean)
    base = base_style(image_id, len(pool))
    cache = {}
    rel = Path(row["file_name"]).relative_to("VOC/images")
    for level_index, level in enumerate(LEVELS):
        c_low, c_high = C_TARGET[level]
        best, tries = None, 0
        for attempt in range(MAX_ATTEMPTS):
            tries += 1
            lam, r, style = attempt_params(image_id, level_index, attempt, level, len(pool), base)
            buf, saved = encode(fda(amp, phase, style_amp(pool, style, shape, cache), lam, r))
            c = luminance_std(saved) / clean_std if clean_std > 0 else float("nan")
            dist = distance_to_range(c, c_low, c_high) if np.isfinite(c) else float("inf")
            if best is None or dist < best[0]:
                best = (dist, lam, r, style, c, buf, attempt)
            if dist == 0.0:
                break
        dist, lam, r, style, c, buf, used = best
        out = out_root / level / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        temp = out.with_suffix(".jpg.part")
        temp.write_bytes(buf.tobytes())
        os.replace(temp, out)
        writer.writerow({
            "image_id": image_id, "split": split, "version": level,
            "path": out.relative_to(DATA_ROOT).as_posix(), "clean_path": row["file_name"],
            "style_path": pool[style], "lam": round(lam, 4), "r": round(r, 5),
            "c": round(c, 6), "attempts": tries, "attempt_used": used, "in_range": int(dist == 0.0),
            "seed": SEED,
        })


FIELDS = ["image_id", "split", "version", "path", "clean_path", "style_path", "lam", "r",
          "c", "attempts", "attempt_used", "in_range", "seed"]


def images(name):
    return json.loads((DATA_ROOT / "protocols" / "PA" / name).read_text(encoding="utf-8"))["images"]


def calibration_rows():
    ids = set(json.loads((DATA_ROOT / "protocols" / "PA" / "calibration_train_200.json")
                         .read_text(encoding="utf-8"))["image_ids"])
    return [r for r in images("train_clean.json") if int(r["id"]) in ids]


def sweep(pool):
    lams = (0.2, 0.4, 0.6, 0.8, 1.0)
    rs = (0.005, 0.01, 0.02, 0.04, 0.08)
    res = {(l, r): [] for l in lams for r in rs}
    for row in calibration_rows():
        clean, shape = load_clean(row)
        cs = luminance_std(clean)
        amp, phase = spectrum(clean)
        sa = style_amp(pool, base_style(int(row["id"]), len(pool)), shape, {})
        for key in res:
            res[key].append(luminance_std(encode(fda(amp, phase, sa, *key))[1]) / cs)
    print("c P10/P50/P90 theo lam (hang) va r (cot)")
    print("lam\\r  " + "".join(f"{r:<21}" for r in rs))
    for l in lams:
        cells = []
        for r in rs:
            q = np.percentile(res[(l, r)], [10, 50, 90])
            cells.append(f"{q[0]:.2f}/{q[1]:.2f}/{q[2]:.2f}".ljust(21))
        print(f"{l:<6} " + "".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--calibration", action="store_true")
    ap.add_argument("--splits", nargs="*", default=[])
    args = ap.parse_args()
    pool = json.loads(POOL_FILE.read_text(encoding="utf-8"))["images"]
    if args.sweep:
        return sweep(pool)
    if args.calibration:
        jobs, out_root = [("train", calibration_rows())], DATA_ROOT / "S3a_calibration"
    else:
        jobs = [(s, images({"train": "train_clean.json", "val": "val_clean.json"}[s])) for s in args.splits]
        out_root = DATA_ROOT / "S3a"
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "settings.json").write_text(json.dumps({
        "seed": SEED, "levels": LEVELS, "c_target": C_TARGET, "max_attempts": MAX_ATTEMPTS,
        "style_pool": POOL_FILE.name, "style_pool_size": len(pool),
        "method": "FDA: tron bien do tan so thap theo tung kenh mau, giu pha anh trong; anh kieu co ve kich thuoc anh trong",
        "save_format": "jpg", "save_quality": SAVE_QUALITY,
    }, indent=2), encoding="utf-8")
    t0 = time.time()
    with open(out_root / "manifest.csv.part", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for split, rows in jobs:
            for i, row in enumerate(rows, 1):
                process(row, split, out_root, pool, writer)
                if i % 500 == 0 or i == len(rows):
                    print(f"[{split}] {i}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    os.replace(out_root / "manifest.csv.part", out_root / "manifest.csv")
    print("DONE", out_root, flush=True)


if __name__ == "__main__":
    main()
