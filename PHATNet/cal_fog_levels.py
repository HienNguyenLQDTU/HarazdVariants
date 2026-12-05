"""Re-measure the fog density of the generated VOC images (CPU only, no PHATNet / no GPU).

For each image: J = clean, H = fogged (read back from the saved JPEG), A = airlight of the image's reference.
t = local least-squares fit of H = J*t + A*(1-t) (same estimator as gen_fog_voc.py, but t is NOT clipped at 0.95);
density = mean(t). Compared with the target (light 0.75 / dense 0.50) -> dataset/VOC/fog_levels_cal.csv
Run: python PHATNet/cal_fog_levels.py [--voc dataset/VOC] [--workers 3] [--limit N]
"""
import argparse, csv, os, sys, time
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, cv2
cv2.setNumThreads(1)
from test_haze_transfer import DATA, find_dir, images, load
from gen_fog_voc import airlight, LEVELS

REFS = {}
def init(haze_dir):
    for p in images(haze_dir):
        REFS[os.path.basename(p)] = airlight(load(p))

def measure(a):
    voc, rel, ref, row = a
    J = load(os.path.join(voc, 'images', rel)); A = REFS[ref]
    d = J - A; sigma = max(J.shape[:2]) / 40.0
    den = cv2.GaussianBlur((d * d).sum(2), (0, 0), sigma)
    out = {}
    for folder, lv in LEVELS:
        H = load(os.path.join(voc, folder, rel))
        num = cv2.GaussianBlur(((H - A) * d).sum(2), (0, 0), sigma)
        out[lv] = float(np.clip(num / (den + 1e-4), 0.02, 1.0).mean())
    return rel, out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--voc', default=os.path.join(DATA, 'VOC')); ap.add_argument('--haze-dir')
    ap.add_argument('--workers', type=int, default=3); ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--light', type=float, default=0.75); ap.add_argument('--dense', type=float, default=0.50)
    a = ap.parse_args(); tg = {'light': a.light, 'dense': a.dense}
    rows = list(csv.DictReader(open(os.path.join(a.voc, 'fog_levels.csv'), encoding='utf-8')))
    if a.limit: rows = rows[:a.limit]
    haze = a.haze_dir or find_dir(os.path.join(DATA, 'NHHaze21'), 'haze')
    jobs = [(a.voc, r['image'], r['ref'], r) for r in rows]
    t0, res = time.time(), {}
    with Pool(a.workers, init, (haze,)) as p:
        for i, (rel, o) in enumerate(p.imap(measure, jobs, chunksize=16), 1):
            res[rel] = o
            if i % 1000 == 0: print('%d/%d %.0fs' % (i, len(jobs), time.time() - t0), flush=True)
    f = ['image', 'ref', 'target_light', 't_light_meas', 'diff_light', 't_light_gen', 'target_dense', 't_dense_meas', 'diff_dense', 't_dense_gen']
    with open(os.path.join(a.voc, 'fog_levels_cal.csv'), 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, f); w.writeheader()
        for r in rows:
            o = res[r['image']]; d = dict(image=r['image'], ref=r['ref'])
            for lv in tg:
                d['target_' + lv] = tg[lv]; d['t_%s_meas' % lv] = round(o[lv], 4)
                d['diff_' + lv] = round(o[lv] - tg[lv], 4); d['t_%s_gen' % lv] = r['t_' + lv]
            w.writerow(d)
    for lv in tg:
        v = np.array([res[r['image']][lv] for r in rows]); e = v - tg[lv]
        print('%-5s target %.2f | measured mean %.4f +- %.4f | diff mean %+.4f | MAE %.4f | max|diff| %.4f | within +-0.05: %d/%d' % (
            lv, tg[lv], v.mean(), v.std(), e.mean(), abs(e).mean(), abs(e).max(), (abs(e) <= .05).sum(), len(v)))
    print('done %.0fs' % (time.time() - t0))

if __name__ == '__main__':
    main()
