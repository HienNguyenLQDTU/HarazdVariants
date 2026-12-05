"""Lap danh sach anh kieu URHI cho S3a, loai anh trung RTTS bang bam cam nhan (pHash).

Khong xoa hay sua anh nao: chi ghi danh sach ra S3a_style_pool.json.
Nguong: khoang cach Hamming cua pHash 64 bit <= 4 thi coi la trung.
"""
import json
import os
from pathlib import Path

import imagehash
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("HARAZD_DATA", ROOT / "dataset"))
THRESHOLD = 4


def hashes(rows):
    out = []
    for r in rows:
        with Image.open(DATA_ROOT / r["file_name"]) as im:
            out.append(imagehash.phash(im.convert("RGB")).hash.flatten())
    return np.asarray(out, dtype=np.uint8)


urhi = json.loads((DATA_ROOT / "protocols" / "URHI" / "style_and_fid_reference.json").read_text(encoding="utf-8"))["images"]
rtts = json.loads((DATA_ROOT / "protocols" / "PA" / "test_RTTS.json").read_text(encoding="utf-8"))["images"]
hu, hr = hashes(urhi), hashes(rtts)
print("da bam", len(hu), "URHI,", len(hr), "RTTS", flush=True)
# khoang cach Hamming = so bit khac nhau
a, b = hu.astype(np.int16), hr.astype(np.int16)
dist = a.sum(1)[:, None] + b.sum(1)[None, :] - 2 * (a @ b.T)
nearest = dist.min(1)
match = dist.argmin(1)
for t in (0, 2, 4, 6, 8, 10):
    print(f"  URHI co anh RTTS cach <= {t}: {(nearest <= t).sum()}")
dup = nearest <= THRESHOLD
pool = sorted(r["file_name"] for r, d in zip(urhi, dup) if not d)
pairs = [{"urhi": urhi[i]["file_name"], "rtts": rtts[int(match[i])]["file_name"], "hamming": int(nearest[i])}
         for i in np.flatnonzero(nearest <= 10)]
(ROOT / "S3a_style_pool.json").write_text(json.dumps({
    "method": "pHash 64 bit, Hamming <= %d so voi RTTS" % THRESHOLD,
    "urhi_total": len(urhi), "excluded": int(dup.sum()), "images": pool,
    "near_pairs_le_10": pairs,
}, indent=1), encoding="utf-8")
print("giu", len(pool), "loai", int(dup.sum()))
