"""Generate two fog levels with PHATNet: Level 1 (light fog) and Level 2 (dense fog).

PHATNet has no density parameter, so each level is reached by closed-loop search:
  1. pick a real hazy reference image (dense level: from the densest references),
  2. scale the model's latent transmission T -> T**k,
  3. measure the result and bisect on k until it hits the level's target.

Density measure: ratio = t_dcp(output) / t_dcp(clean), where t_dcp is the mean dark-channel-prior
transmission. Under the atmospheric scattering model this ratio approximates the mean transmission
of the ADDED fog (1 = no fog, lower = denser).

Defaults: light = 0.75, dense = 0.50, tolerance 0.05, k searched in [0.1, 3].

Output: dataset/PHATNet_fog_levels/{level1_light,level2_dense}/<clean name>.png (same names as the
clean images, so labels carry over), fog_levels.csv, fog_levels_sheet.jpg (clean | light | dense).

Run:  python PHATNet/gen_fog_levels.py [--n 4 | --all] [--light 0.75] [--dense 0.50] [--clean-dir DIR] [--haze-dir DIR]
"""
import argparse, csv, math, os, random, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np, cv2
from test_haze_transfer import (DATA, dcp_transmission, find_dir, find_first, images, load, save, stem, pick)

OUT = os.path.join(DATA, 'PHATNet_fog_levels')
LEVELS = (('level1_light', 'light'), ('level2_dense', 'dense'))


def search_k(evaluate, target, tol, k_lo, k_hi, max_eval=6):
    """evaluate(k) -> (ratio, image); ratio decreases as k grows. Returns best (k, ratio, image, n_eval)."""
    best, n = None, 0
    def ev(k):
        nonlocal best, n
        r, img = evaluate(k); n += 1
        if best is None or abs(r - target) < abs(best[1] - target):
            best = (k, r, img)
        return r
    r = ev(1.0)
    if abs(r - target) <= tol:
        return best + (n,)
    lo, hi = (k_lo, 1.0) if r < target else (1.0, k_hi)   # too dense -> smaller k
    r_end = ev(lo if r < target else hi)                   # is the target reachable at all?
    if abs(r_end - target) <= tol or (r_end < target) == (r < target):
        return best + (n,)                                 # hit, or still on the same side at the limit
    while n < max_eval:
        mid = math.sqrt(lo * hi)
        r = ev(mid)
        if abs(r - target) <= tol:
            break
        if r < target: hi = mid
        else: lo = mid
    return best + (n,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=4, help='number of clean images (ignored with --all)')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--light', type=float, default=0.75)
    ap.add_argument('--dense', type=float, default=0.50)
    ap.add_argument('--tol', type=float, default=0.05)
    ap.add_argument('--k-min', type=float, default=0.1)
    ap.add_argument('--k-max', type=float, default=3.0)
    ap.add_argument('--clean-dir'); ap.add_argument('--haze-dir')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--cpu', action='store_true')
    args = ap.parse_args()
    targets = {'light': args.light, 'dense': args.dense}

    import torch
    from torch.nn import functional as F
    from model.PHATNet import PHATNet

    clean_dir = args.clean_dir or find_dir(os.path.join(DATA, 'NHHaze20'), os.path.join('train', 'gt'))
    haze_dir = args.haze_dir or find_dir(os.path.join(DATA, 'NHHaze21'), 'haze')
    if not clean_dir or not haze_dir:
        raise SystemExit('clean / haze folders not found (run run_test_haze_transfer.bat first, or pass --clean-dir/--haze-dir)')
    cleans, hazes = images(clean_dir), images(haze_dir)
    if not args.all:
        cleans = pick(cleans, args.n)
    for d, _ in LEVELS:
        os.makedirs(os.path.join(OUT, d), exist_ok=True)

    dev = torch.device('cuda' if torch.cuda.is_available() and not args.cpu else 'cpu')
    net = PHATNet()
    state = torch.load(find_first(['PHATNet_NHHaze20.pth']), map_location='cpu')
    if isinstance(state, dict) and 'model_state' in state:
        state = state['model_state']
    net.load_state_dict({k[7:] if k.startswith('module.') else k: v for k, v in state.items()})
    net.to(dev).eval()
    ctl = {'k': 1.0}
    for sub in (net.Haze_Transfer_Net_0, net.Haze_Transfer_Net_1, net.Haze_Transfer_Net_2):
        sub.encoder_T.register_forward_hook(lambda _m, _i, o: o.pow(ctl['k']) if ctl['k'] != 1.0 else None)

    def run(clean, haze, k):
        h, w = clean.shape[:2]
        pad = (0, (-w) % 64, 0, (-h) % 64)
        t = lambda a: F.pad(torch.from_numpy(a.transpose(2, 0, 1)).unsqueeze(0).to(dev), pad, 'reflect')
        ctl['k'] = k
        with torch.no_grad():
            out, _, _ = net(t(haze), t(clean))
        return out[0, :, :h, :w].clamp(0, 1).permute(1, 2, 0).cpu().numpy()

    print('device:', dev, '| %d clean images | %d references | targets' % (len(cleans), len(hazes)), targets, flush=True)
    ref_t = sorted((dcp_transmission(load(p)), p) for p in hazes)        # densest first
    pools = {'dense': [p for _, p in ref_t[: max(1, len(ref_t) // 3)]], 'light': [p for _, p in ref_t]}
    print('reference t_dcp range: %.3f .. %.3f' % (ref_t[0][0], ref_t[-1][0]), flush=True)

    rng, rows, grid, t0 = random.Random(args.seed), [], [], time.time()
    for i, cp in enumerate(cleans):
        clean = load(cp)
        t_clean = dcp_transmission(clean)
        tiles = [clean]
        for folder, lv in LEVELS:
            hp = rng.choice(pools[lv])
            ref = load(hp)
            if ref.shape[:2] != clean.shape[:2]:
                ref = cv2.resize(ref, (clean.shape[1], clean.shape[0]), interpolation=cv2.INTER_AREA)
            def evaluate(k):
                out = run(clean, ref, k)
                return dcp_transmission(out) / t_clean, out
            k, ratio, out, n = search_k(evaluate, targets[lv], args.tol, args.k_min, args.k_max)
            ok = abs(ratio - targets[lv]) <= args.tol
            save(os.path.join(OUT, folder, stem(cp) + '.png'), out)
            rows.append(dict(clean=os.path.basename(cp), level=lv, target=targets[lv], ratio=round(ratio, 4),
                             on_target=int(ok), k=round(k, 4), ref=os.path.basename(hp), n_eval=n,
                             t_dcp_clean=round(t_clean, 4), t_dcp_out=round(ratio * t_clean, 4)))
            print('[%d/%d] %-12s %-5s target %.2f -> ratio %.3f %s k=%.3f ref=%s (%d passes)' % (
                i + 1, len(cleans), stem(cp), lv, targets[lv], ratio, 'OK  ' if ok else 'MISS', k, stem(hp), n), flush=True)
            tiles.append(out)
        if len(grid) < 8:
            grid.append(np.concatenate([cv2.resize(a, (400, 300), interpolation=cv2.INTER_AREA) for a in tiles], 1))

    with open(os.path.join(OUT, 'fog_levels.csv'), 'w', newline='', encoding='utf-8') as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
    save(os.path.join(OUT, 'fog_levels_sheet.jpg'), np.concatenate(grid, 0), 88)
    for _, lv in LEVELS:
        v = [r for r in rows if r['level'] == lv]
        print('%-5s target %.2f | achieved %.3f +- %.3f | on target %d/%d | k %.2f..%.2f' % (
            lv, targets[lv], np.mean([r['ratio'] for r in v]), np.std([r['ratio'] for r in v]),
            sum(r['on_target'] for r in v), len(v), min(r['k'] for r in v), max(r['k'] for r in v)), flush=True)
    print('%.0fs total | outputs in %s\nDONE OK' % (time.time() - t0, OUT), flush=True)


if __name__ == '__main__':
    main()
