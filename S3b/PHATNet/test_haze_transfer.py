"""Test PHATNet haze transfer (haze generation) and measure the density of the haze it generates.

rehaze = PHATNet(haze_reference, clean): puts the haze of a real hazy image onto a clean image.
Windows-safe rewrite of predict_PHATNet_NHHaze20_to_NHHaze21.py, limited to a few image pairs.

Three experiments, all written to dataset/test_PHATNet_out/:
  A  cross   : clean = NHHaze20 gt, reference = NHHaze21 haze        -> does output density follow the reference?
  B  scale   : same as A but latent transmission T replaced by T**k   -> is density controllable? (k = beta multiplier)
  C  paired  : clean = NHHaze21 gt, reference = its own real haze     -> does generated density match the real one?

Density metrics (density.csv):
  t_dcp      mean transmission estimated with the dark channel prior (1 = no haze, lower = denser)
  contrast   std(gray(output)) / std(gray(clean))  (1 = contrast kept, lower = denser)
  T_latent   mean of the model's own latent transmission map at full scale (1 = no haze)

Run:  python PHATNet/test_haze_transfer.py [--n-clean 3] [--n-haze 3] [--n-paired 5] [--scales 0.5,2] [--cpu]
"""
import argparse, csv, glob, os, sys, time, zipfile, traceback
import numpy as np, cv2

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, 'dataset')
OUT = os.path.join(DATA, 'test_PHATNet_out')
LOG = None


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    if LOG:
        LOG.write(s + '\n'); LOG.flush()


# ---------------------------------------------------------------- metrics (numpy only)
def dcp_transmission(img, patch=15, omega=0.95):
    """Mean dark-channel-prior transmission of an RGB float image in [0,1] (He et al. 2009)."""
    k = np.ones((patch, patch), np.uint8)
    dark = cv2.erode(img.min(2), k)
    n = max(1, dark.size // 1000)                       # brightest 0.1 % of the dark channel
    idx = np.argpartition(dark.ravel(), -n)[-n:]
    A = np.maximum(img.reshape(-1, 3)[idx].mean(0), 1e-3)
    t = 1 - omega * cv2.erode((img / A).min(2), k)
    return float(np.clip(t, 0, 1).mean())


def gray(img):
    return img @ np.array([0.299, 0.587, 0.114], np.float32)


def contrast_ratio(out, clean):
    return float(gray(out).std() / max(gray(clean).std(), 1e-6))


def psnr(a, b):
    return float(10 * np.log10(1.0 / max(((a - b) ** 2).mean(), 1e-12)))


# ---------------------------------------------------------------- helpers
def find_first(names):
    for n in names:
        for base in (HERE, DATA, ROOT):
            p = os.path.join(base, n)
            if os.path.isfile(p):
                return p
    return None


def images(d):
    ext = ('.png', '.jpg', '.jpeg', '.bmp')
    return sorted(p for p in glob.glob(os.path.join(d, '*')) if p.lower().endswith(ext))


def find_dir(root, tail):
    tail = os.path.normpath(tail)
    for cur, _, _ in os.walk(root):
        if os.path.normpath(cur).endswith(tail) and images(cur):
            return cur
    return None


def load(p):
    im = cv2.imread(p)
    if im is None:
        raise IOError('cannot read ' + p)
    return cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32) / 255


def save(p, a, q=None):
    bgr = cv2.cvtColor((np.clip(a, 0, 1) * 255).round().astype(np.uint8), cv2.COLOR_RGB2BGR)
    cv2.imwrite(p, bgr, [cv2.IMWRITE_JPEG_QUALITY, q] if q else [])


def stem(p):
    return os.path.splitext(os.path.basename(p))[0]


def pick(lst, n):
    return lst[:: max(1, len(lst) // n)][:n] if n > 0 else []


def sheet(path, header, rows, tw=400):
    """header: list of images for the top row (after an empty corner); rows: lists of images."""
    hh = int(tw * header[0].shape[0] / header[0].shape[1])
    fix = lambda a: cv2.resize(a, (tw, hh), interpolation=cv2.INTER_AREA)
    top = np.concatenate([np.ones((hh, tw, 3), np.float32)] + [fix(a) for a in header], 1)
    save(path, np.concatenate([top] + [np.concatenate([fix(a) for a in r], 1) for r in rows], 0), 88)


# ---------------------------------------------------------------- main
def main():
    global LOG
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-clean', type=int, default=3)
    ap.add_argument('--n-haze', type=int, default=3)
    ap.add_argument('--n-paired', type=int, default=5)
    ap.add_argument('--scales', default='0.5,2', help='T**k density scales for experiment B')
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    LOG = open(os.path.join(OUT, 'test_log.txt'), 'w', encoding='utf-8')

    import torch
    from torch.nn import functional as F
    sys.path.insert(0, HERE)
    from model.PHATNet import PHATNet

    log('python', sys.version.split()[0], '| torch', torch.__version__,
        '| cuda available:', torch.cuda.is_available())
    use_cuda = torch.cuda.is_available() and not args.cpu
    if use_cuda:
        log('gpu:', torch.cuda.get_device_name(0),
            '| %.1f GB' % (torch.cuda.get_device_properties(0).total_memory / 2**30))
    dev = torch.device('cuda' if use_cuda else 'cpu')

    # --- data: unzip NHHaze20 if only the zip is there
    nh20, nh21 = os.path.join(DATA, 'NHHaze20'), os.path.join(DATA, 'NHHaze21')
    z = os.path.join(DATA, 'NHHaze20.zip')
    if not os.path.isdir(nh20) and os.path.isfile(z):
        log('extracting', z)
        with zipfile.ZipFile(z) as f:
            top = {n.split('/')[0] for n in f.namelist()}
            f.extractall(DATA if top == {'NHHaze20'} else nh20)
    clean_dir = find_dir(nh20, os.path.join('train', 'gt')) or find_dir(nh20, 'gt')
    haze_dir, gt21_dir = find_dir(nh21, 'haze'), find_dir(nh21, 'gt')
    log('clean dir:', clean_dir, '| haze dir:', haze_dir, '| NHHaze21 gt dir:', gt21_dir)
    if not clean_dir or not haze_dir:
        raise SystemExit('dataset folders not found')
    all_clean, all_haze = images(clean_dir), images(haze_dir)
    log('found %d clean, %d haze images' % (len(all_clean), len(all_haze)))
    cleans, hazes = pick(all_clean, args.n_clean), pick(all_haze, args.n_haze)

    # --- model
    w = find_first(['PHATNet_NHHaze20.pth'])
    if not w:
        raise SystemExit('PHATNet_NHHaze20.pth not found in PHATNet/, dataset/ or repo root')
    net = PHATNet()
    state = torch.load(w, map_location='cpu')
    if isinstance(state, dict) and 'model_state' in state:
        state = state['model_state']
    state = {k[7:] if k.startswith('module.') else k: v for k, v in state.items()}
    net.load_state_dict(state)  # strict: fails loudly if weights do not match the code
    net.to(dev).eval()
    log('weights:', w, '| params: %.2f M' % (sum(p.numel() for p in net.parameters()) / 1e6))

    # hook on every latent-transmission encoder: T -> T**k, and record mean T of the full-scale net
    ctl = {'k': 1.0, 'T': float('nan')}
    def make_hook(record):
        def hook(_m, _i, o):
            if record:
                ctl['T'] = float(o.mean())
            return o.pow(ctl['k']) if ctl['k'] != 1.0 else None
        return hook
    net.Haze_Transfer_Net_0.encoder_T.register_forward_hook(make_hook(True))
    net.Haze_Transfer_Net_1.encoder_T.register_forward_hook(make_hook(False))
    net.Haze_Transfer_Net_2.encoder_T.register_forward_hook(make_hook(False))

    times = []
    def run(clean, haze, k=1.0):
        h, w_ = clean.shape[:2]
        if haze.shape[:2] != (h, w_):
            haze = cv2.resize(haze, (w_, h), interpolation=cv2.INTER_AREA)
        pad = (0, (-w_) % 64, 0, (-h) % 64)
        t = lambda a: F.pad(torch.from_numpy(a.transpose(2, 0, 1)).unsqueeze(0).to(dev), pad, 'reflect')
        ctl['k'] = k
        if use_cuda: torch.cuda.synchronize()
        t0 = time.time()
        with torch.no_grad():
            out, _, _ = net(t(haze), t(clean))
        if use_cuda: torch.cuda.synchronize()
        times.append(time.time() - t0)
        return out[0, :, :h, :w_].clamp(0, 1).permute(1, 2, 0).cpu().numpy(), haze

    rows_csv = []
    def record(exp, cp, hp, k, clean, ref, out, extra=None):
        r = dict(exp=exp, clean=stem(cp), ref=stem(hp), k=k,
                 t_dcp_clean=dcp_transmission(clean), t_dcp_ref=dcp_transmission(ref),
                 t_dcp_out=dcp_transmission(out), contrast_out=contrast_ratio(out, clean),
                 T_latent=ctl['T'], mean_out=float(out.mean()), psnr_vs_real='', contrast_real='')
        r.update(extra or {})
        rows_csv.append(r)
        log('%-6s clean=%-8s ref=%-5s k=%-4g  t_dcp clean/ref/out = %.3f / %.3f / %.3f  contrast=%.3f  T_latent=%.3f %s' % (
            exp, r['clean'], r['ref'], k, r['t_dcp_clean'], r['t_dcp_ref'], r['t_dcp_out'], r['contrast_out'], r['T_latent'],
            ('psnr_vs_real=%.2f contrast_real=%.3f' % (r['psnr_vs_real'], r['contrast_real'])) if extra else ''))
        if np.isnan(out).any():
            raise RuntimeError('NaN in output')

    # --- A: cross-domain transfer
    log('\n== A cross: NHHaze20 clean x NHHaze21 haze reference')
    refs, grid = [load(p) for p in hazes], []
    for cp in cleans:
        clean, row = load(cp), []
        for hp, ref in zip(hazes, refs):
            out, ref_r = run(clean, ref)
            save(os.path.join(OUT, 'A_clean_%s__ref_%s.png' % (stem(cp), stem(hp))), out)
            record('cross', cp, hp, 1.0, clean, ref_r, out)
            row.append(out)
        grid.append([clean] + row)
    sheet(os.path.join(OUT, 'A_contact_sheet.jpg'), refs, grid)

    # --- B: density scaling T**k on the first clean image
    scales = [float(s) for s in args.scales.split(',') if s.strip()]
    if scales and cleans:
        log('\n== B scale: latent T -> T**k (k<1 thinner, k>1 denser)')
        cp, clean = cleans[0], load(cleans[0])
        grid = []
        for k in sorted(set(scales + [1.0])):
            row = []
            for hp, ref in zip(hazes, refs):
                out, ref_r = run(clean, ref, k)
                if k != 1.0:
                    save(os.path.join(OUT, 'B_clean_%s__ref_%s__k%g.png' % (stem(cp), stem(hp), k)), out)
                    record('scale', cp, hp, k, clean, ref_r, out)
                row.append(out)
            grid.append([clean] + row)
        sheet(os.path.join(OUT, 'B_density_scale_sheet.jpg'), refs, grid)

    # --- C: paired check on NHHaze21 (unseen during training): rehaze(gt, own haze) vs the real haze
    if gt21_dir and args.n_paired > 0:
        log('\n== C paired: NHHaze21 gt + its own real haze as reference')
        hz = {stem(p): p for p in all_haze}
        pairs = [(g, hz[stem(g)]) for g in images(gt21_dir) if stem(g) in hz]
        grid = []
        for gp, hp in pick(pairs, args.n_paired):
            clean, real = load(gp), load(hp)
            out, real_r = run(clean, real)
            save(os.path.join(OUT, 'C_paired_%s.png' % stem(gp)), out)
            record('paired', gp, hp, 1.0, clean, real_r, out,
                   dict(psnr_vs_real=psnr(out, real_r), contrast_real=contrast_ratio(real_r, clean)))
            grid.append([clean, real_r, out])
        if grid:  # columns: clean | real haze | generated
            save(os.path.join(OUT, 'C_paired_sheet.jpg'),
                 np.concatenate([np.concatenate([cv2.resize(a, (400, 300), interpolation=cv2.INTER_AREA) for a in r], 1) for r in grid], 0), 88)

    # --- summary
    with open(os.path.join(OUT, 'density.csv'), 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows_csv[0].keys()))
        wr.writeheader(); wr.writerows(rows_csv)
    log('\n== summary (t_dcp: 1 = clear, lower = denser haze)')
    A = [r for r in rows_csv if r['exp'] == 'cross']
    if len(A) > 2:
        x, y = np.array([r['t_dcp_ref'] for r in A]), np.array([r['t_dcp_out'] for r in A])
        log('A: t_dcp ref %.3f +- %.3f | out %.3f +- %.3f | mean(out - ref) = %+.3f' % (x.mean(), x.std(), y.mean(), y.std(), (y - x).mean()))
        for name in sorted({r['ref'] for r in A}):
            v = [r['t_dcp_out'] for r in A if r['ref'] == name]
            log('   ref %s: t_dcp_ref %.3f -> out over %d clean images: %.3f +- %.3f' % (
                name, [r['t_dcp_ref'] for r in A if r['ref'] == name][0], len(v), np.mean(v), np.std(v)))
    for k in sorted({r['k'] for r in rows_csv if r['exp'] == 'scale'} | ({1.0} if scales else set())):
        v = [r for r in rows_csv if r['k'] == k and r['clean'] == stem(cleans[0]) and r['exp'] in ('scale', 'cross')]
        if v:
            log('B: k=%-4g mean t_dcp_out %.3f | contrast %.3f | T_latent %.3f' % (
                k, np.mean([r['t_dcp_out'] for r in v]), np.mean([r['contrast_out'] for r in v]), np.mean([r['T_latent'] for r in v])))
    C = [r for r in rows_csv if r['exp'] == 'paired']
    if C:
        log('C: t_dcp real %.3f vs generated %.3f | contrast real %.3f vs generated %.3f | PSNR vs real %.2f dB' % (
            np.mean([r['t_dcp_ref'] for r in C]), np.mean([r['t_dcp_out'] for r in C]),
            np.mean([r['contrast_real'] for r in C]), np.mean([r['contrast_out'] for r in C]),
            np.mean([r['psnr_vs_real'] for r in C])))
    if use_cuda:
        log('peak gpu memory: %.2f GB' % (torch.cuda.max_memory_allocated() / 2**30))
    log('%d forward passes, mean %.2fs each (first includes warm-up)' % (len(times), sum(times) / len(times)))
    log('outputs in', OUT)
    log('DONE OK')


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        log(traceback.format_exc())
        log('FAILED')
        raise
