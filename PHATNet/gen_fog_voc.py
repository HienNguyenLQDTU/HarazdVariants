"""Generate two fog levels for the VOC images with PHATNet (see todo.md).

  Level 1 (Light Fog): added fog keeps 0.75 +- 0.05 of the transmission
  Level 2 (Dense Fog): added fog keeps 0.50 +- 0.05 of the transmission

PHATNet has no density parameter and scaling its latent transmission cannot reach the dense level
(tested: 0/8 on target). So density is set in image space, from ONE PHATNet pass per image:
  1. H = PHATNet(real hazy reference, clean J)            -> non-homogeneous haze pattern
  2. A = airlight of the reference (dark channel prior)
  3. t = local least-squares fit of H = J*t + A*(1-t)      -> transmission map of the fog PHATNet added
  4. per level: out = J*t**g + A*(1 - t**g), g solved by bisection so that mean(t**g) = target

mean(t**g) is exactly the mean transmission kept by the added fog, so every image lands on target.
Both levels of an image share the same reference, i.e. the same fog pattern at two densities.

Output (file names and sub-folders mirror <voc>/images, so the annotations carry over):
  <voc>/image_Level_1_Light_Fog/<split>/<name>.jpg
  <voc>/image_Level_3_Dense_Fog/<split>/<name>.jpg
  <voc>/fog_levels.csv, <voc>/fog_levels_sheet.jpg (clean | light | dense)

Run:  python PHATNet/gen_fog_voc.py [--voc dataset/VOC] [--lists a.json b.json] [--limit N] [--light 0.75] [--dense 0.50]
Resumable: images whose two outputs already exist are skipped.
"""
import argparse, csv, os, sys, time, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, cv2
from test_haze_transfer import DATA, dcp_transmission, find_dir, find_first, images, load, stem

LEVELS = (('image_Level_1_Light_Fog', 'light'), ('image_Level_3_Dense_Fog', 'dense'))
EXT = ('.jpg', '.jpeg', '.png', '.bmp')


def airlight(img, patch=15):
    """Mean colour of the brightest 0.1 % of the dark channel (He et al. 2009)."""
    dark = cv2.erode(img.min(2), np.ones((patch, patch), np.uint8))
    n = max(1, dark.size // 1000)
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    return np.clip(img.reshape(-1, 3)[idx].mean(0), 0.5, 1.0).astype(np.float32)


def fit_transmission(J, H, A, t_max=0.95):
    """Per-pixel t minimising |H - (J*t + A*(1-t))|^2 over a Gaussian neighbourhood."""
    d = J - A
    sigma = max(J.shape[:2]) / 40.0
    num = cv2.GaussianBlur(((H - A) * d).sum(2), (0, 0), sigma)
    den = cv2.GaussianBlur((d * d).sum(2), (0, 0), sigma)
    return np.clip(num / (den + 1e-4), 0.02, t_max)       # t_max < 1 keeps every target reachable


def solve_gamma(t, target, lo=0.01, hi=100.0):
    """g with mean(t**g) = target (mean is strictly decreasing in g)."""
    for _ in range(40):
        g = (lo * hi) ** 0.5
        if (t ** g).mean() > target: lo = g
        else: hi = g
    return (lo * hi) ** 0.5


def save_like(path, a):
    bgr = cv2.cvtColor((np.clip(a, 0, 1) * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
    tmp = path + '.tmp' + os.path.splitext(path)[1]
    if not cv2.imwrite(tmp, bgr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise IOError('cannot write ' + path)
    os.replace(tmp, path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--voc', default=os.path.join(DATA, 'VOC'))
    ap.add_argument('--haze-dir')
    ap.add_argument('--light', type=float, default=0.75)
    ap.add_argument('--dense', type=float, default=0.50)
    ap.add_argument('--limit', type=int, default=0, help='only the first N images per split (0 = all)')
    ap.add_argument('--lists', nargs='*', help='COCO json files; only their images are processed')
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()
    targets = {'light': args.light, 'dense': args.dense}

    import torch
    from torch.nn import functional as F
    from model.PHATNet import PHATNet

    img_root = os.path.join(args.voc, 'images')
    todo = []
    for cur, dirs, files in os.walk(img_root):
        dirs.sort()
        names = sorted(f for f in files if f.lower().endswith(EXT))
        for f in (names[:args.limit] if args.limit else names):
            todo.append(os.path.relpath(os.path.join(cur, f), img_root))
    if args.lists:                                        # keep only the images named in the COCO files
        import json
        keep = set()
        for lp in args.lists:
            for im in json.load(open(lp, encoding='utf-8'))['images']:
                keep.add(im['file_name'].replace('\\', '/').split('/images/', 1)[-1])
        have = {r.replace('\\', '/') for r in todo}
        if keep - have:
            raise SystemExit('%d listed images not found under %s, e.g. %s' % (len(keep - have), img_root, sorted(keep - have)[:3]))
        todo = [r for r in todo if r.replace('\\', '/') in keep]
    if not todo:
        raise SystemExit('no images under ' + img_root)
    haze_dir = args.haze_dir or find_dir(os.path.join(DATA, 'NHHaze21'), 'haze')
    if not haze_dir:
        raise SystemExit('haze reference folder not found (pass --haze-dir)')
    refs = [(p, load(p)) for p in images(haze_dir)]
    refs = [(p, im, airlight(im)) for p, im in refs]

    dev = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    net = PHATNet()
    state = torch.load(find_first(['PHATNet_NHHaze20.pth']), map_location='cpu')
    if isinstance(state, dict) and 'model_state' in state:
        state = state['model_state']
    net.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in state.items()})
    net.to(dev).eval()

    def rehaze(clean, haze):
        h, w = clean.shape[:2]
        pad = (0, (-w) % 64, 0, (-h) % 64)
        t = lambda a: F.pad(torch.from_numpy(a.transpose(2, 0, 1)).unsqueeze(0).to(dev), pad, 'reflect')
        with torch.no_grad():
            out, _, _ = net(t(haze), t(clean))
        return out[0, :, :h, :w].clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    csv_path = os.path.join(args.voc, 'fog_levels.csv')
    fields = ['image', 'ref', 't_phatnet', 'gamma_light', 't_light', 'dcp_ratio_light',
              'gamma_dense', 't_dense', 'dcp_ratio_dense']
    new_csv = not os.path.isfile(csv_path)
    fcsv = open(csv_path, 'a', newline='', encoding='utf-8')
    wr = csv.DictWriter(fcsv, fieldnames=fields)
    if new_csv:
        wr.writeheader()

    print('device: %s | %d images | %d references | targets %s' % (dev, len(todo), len(refs), targets), flush=True)
    grid, done, skipped, failed, t0 = [], 0, 0, 0, time.time()
    sums = {lv: [] for _, lv in LEVELS}
    for i, rel in enumerate(todo):
        outs = {lv: os.path.join(args.voc, folder, rel) for folder, lv in LEVELS}
        if all(os.path.isfile(p) for p in outs.values()):
            skipped += 1
            continue
        try:
            clean = load(os.path.join(img_root, rel))
            hp, ref, A = refs[zlib.crc32(rel.replace('\\', '/').encode()) % len(refs)]   # fixed per image
            if ref.shape[:2] != clean.shape[:2]:
                ref = cv2.resize(ref, (clean.shape[1], clean.shape[0]), interpolation=cv2.INTER_AREA)
            t = fit_transmission(clean, rehaze(clean, ref), A)
            row = dict(image=rel.replace('\\', '/'), ref=os.path.basename(hp), t_phatnet=round(float(t.mean()), 4))
            t_clean, tiles = dcp_transmission(clean), [clean]
            for lv, path in outs.items():
                g = solve_gamma(t, targets[lv])
                tg = (t ** g)[..., None]
                out = clean * tg + A * (1 - tg)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                save_like(path, out)
                row['gamma_' + lv], row['t_' + lv] = round(g, 4), round(float(tg.mean()), 4)
                row['dcp_ratio_' + lv] = round(dcp_transmission(out) / max(t_clean, 1e-6), 4)
                sums[lv].append(row['t_' + lv])
                tiles.append(out)
            wr.writerow(row); done += 1
            if len(grid) < 8 and done % 37 == 1:
                grid.append(np.concatenate([cv2.resize(a, (400, 300), interpolation=cv2.INTER_AREA) for a in tiles], 1))
        except Exception as e:
            failed += 1
            print('FAIL %s: %s' % (rel, e), flush=True)
        if (i + 1) % 500 == 0:
            fcsv.flush()
            print('progress %d/%d | new %d skipped %d failed %d | %.0fs' % (i + 1, len(todo), done, skipped, failed, time.time() - t0), flush=True)
    fcsv.close()
    if grid:
        save_like(os.path.join(args.voc, 'fog_levels_sheet.jpg'), np.concatenate(grid, 0))
    for _, lv in LEVELS:
        if sums[lv]:
            v = np.array(sums[lv])
            print('%-5s target %.2f | mean transmission kept %.3f +- %.3f | within +-0.05: %d/%d' % (
                lv, targets[lv], v.mean(), v.std(), int((abs(v - targets[lv]) <= 0.05).sum()), len(v)), flush=True)
    print('new %d | skipped %d | failed %d | %.0fs | outputs in %s\nDONE %s' % (
        done, skipped, failed, time.time() - t0, args.voc, 'OK' if not failed else 'WITH FAILURES'), flush=True)


if __name__ == '__main__':
    main()
