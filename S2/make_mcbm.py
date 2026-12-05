"""Sinh ngan hang ban do mat do MCBM (Markov chain + chuyen dong Brown).

Thuat toan giu theo cloor/HazeFlow haze_generation/brownian_motion_generation.py:
luoi 256x256, so buoc = 256*256*{5,6,7}, lam tron Gauss sigma {15,25,35},
Z_int = sigma*Z_smoothed + Z, chuan hoa min-max ve 0-1, luu PNG 8 bit.
Khac ban goc: moi lua chon ngau nhien deu lay tu RandomState(so thu tu ban do)
de chay lai ra dung ban do cu (ban goc de vi tri dau va sigma khong co seed).
"""
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

OUT = Path(os.environ.get("HARAZD_DATA", Path(__file__).resolve().parent / "dataset")) / "MCBM"
N = 256


def make(n):
    out = OUT / f"{n}.png"
    if out.is_file():
        return n
    rs = np.random.RandomState(n)
    iters = int(rs.choice([5, 6, 7]))
    sigma = int(rs.choice([15, 25, 35]))
    row, col = int(rs.randint(0, N - 1)), int(rs.randint(0, N - 1))
    num = N * N * iters
    inc = rs.normal(0.0, 1.0, size=(num, 2)).astype(np.int64).tolist()  # cat ve 0 nhu int()
    u = rs.rand(num).tolist()
    z = [0] * (N * N)
    z[row * N + col] = 1
    last = N - 1
    for i in range(num):
        r = u[i]
        if r < 0.25 and row > 0:
            row -= 1
        elif r < 0.5 and row < last:
            row += 1
        elif r < 0.75 and col > 0:
            col -= 1
        elif col < last:
            col += 1
        z[row * N + col] += 1
        d = inc[i]
        row = (row + d[0]) % N
        col = (col + d[1]) % N
        z[row * N + col] += 1
    Z = np.asarray(z, dtype=np.float64).reshape(N, N)
    Z = sigma * gaussian_filter(Z, sigma=sigma) + Z
    Z = (Z - Z.min()) / (Z.max() - Z.min())
    cv2.imwrite(str(out), (Z * 255).astype(np.uint8))
    return n


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(6) as pool:
        for k, _ in enumerate(pool.imap_unordered(make, range(count)), 1):
            if k % 100 == 0 or k == count:
                print(f"{k}/{count}", flush=True)
    print("DONE")
