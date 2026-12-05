"""Parameter tuning on Total-Text (test split, non-curved legible words), separate from the evaluation videos.

1. word selection: GT polygons with orientation h/m, quad height >= 14 px; reference = RapidOCR on the
   original crop, kept only if it equals the GT transcription (NED == 0);
2. stroke-mask check against the Total-Text pixel ground truth (IoU / precision / recall inside the quad);
3. AesFA stylisation of the selected images for every style (cached PNG);
4. grid search of M2/M3/M4 parameters and gate thresholds per style. Objective per word:
       J = (1 - NED) - LAMBDA * d_in / 255,   d_in = mean |out - AesFA| inside the quad (RGB, 0..255)
"""
import os, sys, re, ast, itertools, argparse, time
import numpy as np, cv2, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from strokes import stroke_mask, band_mask
import methods

LAMBDA = 1.0
TT = os.path.join(WORK, 'tt')
GT_TXT = os.path.join(DATASETS, 'totaltext_gt_txt_legacy', 'Test')
GT_PIX = os.path.join(DATASETS, 'totaltext_gt_pixel', 'Test')

GRID = {
    'M2': [dict(k=k, sig_rel=s, dil=d) for k, s, d in itertools.product([0.5, 1.0, 1.5, 2.0], [0.15, 0.3, 0.5], [1, 2])],
    'M3': [dict(cmin=c, tau=t, dil=d, chroma=ch) for c, t, d, ch in
           itertools.product([15.0, 25.0, 40.0], [0.0, 0.5, 1.0], [1, 2], ['keep', 'median'])],
    'M4': [dict(r=r, eps=e) for r, e in itertools.product([2, 4, 8], [1e-3, 1e-2, 1e-1])],
}
GATE_ENTER = [0.5, 0.7, 0.8, 0.9, 1.01]   # 1.01 = always on


def parse_gt(p):
    out = []
    for line in open(p, encoding='utf8', errors='ignore'):
        mx = re.search(r'x: \[\[([^\]]*)\]\]', line); my = re.search(r'y: \[\[([^\]]*)\]\]', line)
        mo = re.search(r"ornt: \[u?'([^']*)'\]", line); mt = re.search(r"transcriptions: \[u?['\"](.*)['\"]\]", line)
        if not (mx and my and mo and mt):
            continue
        xs = np.array(mx.group(1).split(), float); ys = np.array(my.group(1).split(), float)
        if len(xs) != len(ys) or len(xs) < 4:
            continue
        out.append({'poly': np.stack([xs, ys], 1), 'ornt': mo.group(1), 'text': mt.group(1)})
    return out


def select(max_words=400):
    p = os.path.join(TT, 'words.json')
    if os.path.exists(p):
        return jload(p)
    files = sorted(glob.glob(os.path.join(TT_IMG, 'Test', '*.jpg')), key=lambda f: int(re.findall(r'\d+', os.path.basename(f))[0]))
    words, nimg = [], 0
    for f in files:
        name = os.path.splitext(os.path.basename(f))[0]
        gp = os.path.join(GT_TXT, 'poly_gt_%s.txt' % name)
        if not os.path.exists(gp):
            continue
        im = imread(f); H, W = im.shape[:2]
        s = min(1.0, 1280 / max(H, W))
        nh, nw = int(round(H * s / 8) * 8), int(round(W * s / 8) * 8)
        sx, sy = nw / W, nh / H
        im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        cand = []
        for g in parse_gt(gp):
            if g['ornt'] not in ('h', 'm') or g['text'] == '#' or len(norm_text(g['text'])) < 2:
                continue
            poly = g['poly'] * [sx, sy]
            q = order_quad(cv2.boxPoints(cv2.minAreaRect(poly.astype(np.float32))))
            if quad_hw(q)[0] < 14:
                continue
            cand.append((q, poly, g['text']))
        if not cand:
            continue
        rec = recognize([crop_quad(im, q) for q, _, _ in cand])
        got = [(q, poly, t, r) for (q, poly, t), r in zip(cand, rec) if ned(r[0], t) == 0]
        if not got:
            continue
        imwrite(os.path.join(TT, 'orig', name + '.png'), im)
        for q, poly, t, r in got:
            words.append({'img': name, 'quad': q.tolist(), 'poly': poly.tolist(), 'ref': t, 'scale': [sx, sy]})
        nimg += 1
        if len(words) >= max_words:
            break
    jsave(words, p)
    print('selected', len(words), 'words in', nimg, 'images', flush=True)
    return words


def mask_check(words):
    rows = []
    vis = []
    for i, w in enumerate(words):
        im = imread(os.path.join(TT, 'orig', w['img'] + '.png'))
        gt = cv2.imread(os.path.join(GT_PIX, w['img'] + '.jpg'), 0)
        gt = cv2.resize(gt, (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST) > 127
        L = luma(im)
        m, inf = stroke_mask(L, w['quad'], return_info=True)
        x0, y0, x1, y1 = inf['bbox']
        qm = np.zeros(m.shape, np.uint8)
        cv2.fillPoly(qm, [np.round(np.array(w['quad']) - [x0, y0]).astype(np.int32)], 1)
        g = gt[y0:y1, x0:x1] & (qm > 0)
        tp = (m & g).sum(); fp = (m & ~g).sum(); fn = (~m & g).sum()
        rows.append({'img': w['img'], 'ref': w['ref'], 'h': inf['h'], 'iou': tp / max(tp + fp + fn, 1),
                     'prec': tp / max(tp + fp, 1), 'rec': tp / max(tp + fn, 1), 'valid': inf['valid'],
                     'method': inf.get('method', ''), 'dark': inf.get('dark', None)})
        if len(vis) < 40:
            c = im[y0:y1, x0:x1]
            a = np.zeros_like(c); a[g] = (0, 255, 0)
            b = np.zeros_like(c); b[m] = (0, 255, 255)
            row = np.concatenate([c, a, b], 1)
            sc = 64 / row.shape[0]
            vis.append(cv2.resize(row, (int(row.shape[1] * sc), 64)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'tune', 'mask_vs_gt.csv'), index=False)
    W = max(v.shape[1] for v in vis)
    sheet = np.concatenate([cv2.copyMakeBorder(v, 2, 2, 0, W - v.shape[1], cv2.BORDER_CONSTANT) for v in vis], 0)
    imwrite(os.path.join(OUT, 'tune', 'mask_vs_gt_examples.png'), sheet, level=3)
    print('mask vs GT: IoU %.3f  prec %.3f  rec %.3f  valid %.2f' % (df.iou.mean(), df.prec.mean(), df.rec.mean(), df.valid.mean()))
    return df


def stylize_tt(words):
    import torch
    from s2_stylize import load_style, to_tensor, to_bgr
    from aesfa_compat import load_aesfa
    E, S, G = load_aesfa(device='cuda')
    imgs = sorted({w['img'] for w in words})
    with torch.no_grad():
        for st in styles():
            sc = S.forward_test(load_style(st, 'cuda'), 'style')
            for n in imgs:
                p = os.path.join(TT, st, n + '.png')
                if os.path.exists(p):
                    continue
                x = to_tensor(imread(os.path.join(TT, 'orig', n + '.png')), 'cuda')
                imwrite(p, to_bgr(G.forward_test(E.forward_test(x, 'content'), sc)))


def make_insts(orig, ws, alpha=1.0):
    L = luma(orig); out = []
    for w in ws:
        m, inf = stroke_mask(L, w['quad'], return_info=True)
        out.append({'bbox': inf['bbox'], 'mask': m, 'dark': inf.get('dark', False), 'valid': inf['valid'],
                    'quad': np.array(w['quad'], np.float32), 'h': inf['h'], 'alpha': alpha, 'ref': w['ref']})
    return out


def d_in(out, styl, quad):
    m = quad_mask(out.shape, quad)
    return float(np.abs(out.astype(np.int16) - styl.astype(np.int16))[m].mean())


def tune_style(st):
    from common import get_ocr
    words = jload(os.path.join(TT, 'words.json'))
    by = {}
    for w in words:
        by.setdefault(w['img'], []).append(w)
    rows = []
    for n, ws in by.items():
        orig = imread(os.path.join(TT, 'orig', n + '.png')); styl = imread(os.path.join(TT, st, n + '.png'))
        insts = make_insts(orig, ws)
        r0 = recognize([crop_quad(styl, it['quad']) for it in insts])
        rd0 = [1 - ned(r[0], it['ref']) for r, it in zip(r0, insts)]
        for j, it in enumerate(insts):
            rows.append(dict(style=st, img=n, wi=j, method='M0', cfg='', ned=1 - rd0[j],
                             exact=int(norm_text(r0[j][0]) == norm_text(it['ref'])), d_in=0.0, r0=rd0[j]))
        for meth, grid in GRID.items():
            for ci, P in enumerate(grid):
                out = methods.repair(meth, orig, styl, insts, P)
                rr = recognize([crop_quad(out, it['quad']) for it in insts])
                for j, (r, it) in enumerate(zip(rr, insts)):
                    rows.append(dict(style=st, img=n, wi=j, method=meth, cfg=str(P), ned=ned(r[0], it['ref']),
                                     exact=int(norm_text(r[0]) == norm_text(it['ref'])),
                                     d_in=d_in(out, styl, it['quad']), r0=rd0[j]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'tune', 'grid_%s.csv.gz' % st), index=False)
    return st


def summarize():
    df = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, 'tune', 'grid_*.csv.gz'))])
    df['J'] = (1 - df.ned) - LAMBDA * df.d_in / 255
    agg = df.groupby(['method', 'cfg', 'style']).agg(read=('ned', lambda x: 1 - x.mean()), acc=('exact', 'mean'),
                                                      d_in=('d_in', 'mean'), J=('J', 'mean')).reset_index()
    agg.to_csv(os.path.join(OUT, 'tune', 'grid_summary.csv'), index=False)
    best = {}
    for meth in GRID:
        a = agg[agg.method == meth]
        per = a.loc[a.groupby('style').J.idxmax()][['style', 'cfg', 'read', 'acc', 'd_in', 'J']]
        gen_cfg = a.groupby('cfg').J.mean().idxmax()
        gen = a[a.cfg == gen_cfg].set_index('style')
        per = per.set_index('style')
        per['generic_J'] = gen.J; per['cost'] = per.J - gen.J
        best[meth] = {'per_style': {s: ast.literal_eval(c) for s, c in per.cfg.items()},
                      'generic': ast.literal_eval(gen_cfg), 'table': per.reset_index().to_dict('records')}
    # gate threshold (single-image version: ON if r0 < enter, alpha 1), using generic params
    gates = []
    for meth in GRID:
        g = df[(df.method == meth) & (df.cfg == str(best[meth]['generic']))]
        m0 = df[df.method == 'M0'].set_index(['style', 'img', 'wi'])
        g = g.set_index(['style', 'img', 'wi'])
        for e in GATE_ENTER:
            on = g.r0 < e
            ned_ = np.where(on, g.ned, m0.loc[g.index].ned); din = np.where(on, g.d_in, 0)
            for st in sorted(set(g.index.get_level_values(0))):
                sel = g.index.get_level_values(0) == st
                gates.append(dict(method=meth, enter=e, style=st, read=1 - ned_[sel].mean(), d_in=din[sel].mean(),
                                  J=(1 - ned_[sel] - LAMBDA * din[sel] / 255).mean(), frac_on=on[sel].mean()))
    gates = pd.DataFrame(gates); gates.to_csv(os.path.join(OUT, 'tune', 'gate_summary.csv'), index=False)
    best['gate_enter'] = {meth: {'per_style': gates[gates.method == meth].loc[gates[gates.method == meth].groupby('style').J.idxmax()].set_index('style').enter.to_dict(),
                                 'generic': float(gates[gates.method == meth].groupby('enter').J.mean().idxmax())}
                          for meth in GRID}
    jsave(best, os.path.join(WORK, 'best_params.json'))
    m0 = df[df.method == 'M0'].groupby('style').agg(read=('ned', lambda x: 1 - x.mean()), acc=('exact', 'mean'))
    print(m0); print({k: v['generic'] for k, v in best.items() if k in GRID}); print(best['gate_enter'])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--steps', nargs='*', default=['select', 'mask', 'stylize', 'grid', 'summary'])
    a = ap.parse_args()
    seed_all(); os.makedirs(os.path.join(OUT, 'tune'), exist_ok=True)
    words = select() if 'select' in a.steps or True else None
    if 'mask' in a.steps: mask_check(words)
    if 'stylize' in a.steps: stylize_tt(words)
    if 'grid' in a.steps:
        todo = [s for s in styles() if not os.path.exists(os.path.join(OUT, 'tune', 'grid_%s.csv.gz' % s))]
        with Pool(min(6, max(1, len(todo)))) as p:
            for s in p.imap_unordered(tune_style, todo):
                print('tuned', s, flush=True)
    if 'summary' in a.steps: summarize()
