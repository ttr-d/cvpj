"""Stage 2 evaluation: every variant x style x video. Writes per-instance and per-frame metric tables.

Per instance-frame: NED / exact match of recognition on the output crop vs. the track's reference text.
Per frame:
  d_out  mean |out - AesFA_T0| (RGB 0..255) outside all text quads grown by 0.3h   (style preservation)
  d_in   same inside the text quads                                               (amount of change)
  tw_all / tw_txt  (half resolution) flow-aligned temporal error |out_t - warp(out_{t-1})| on non-occluded pixels,
         whole frame / text quads (flow + occlusion from the ORIGINAL frames); 'ORIG' rows give the floor
  fringe   mean |grad a| + |grad b| (Lab, Sobel) in the stroke edge band (r=2)
  fringe420 same after a simulated yuv420 round trip (chroma 2x down/up)
  dab_band mean |delta ab| vs AesFA_T0 in the stroke edge band
  ms     repair time (CPU, numpy/OpenCV, reference only)
Style descriptors (T0 base): hf energy & chroma outside text, stroke/background L contrast per instance.
"""
import os, sys, argparse
import numpy as np, cv2, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from strokes import band_mask
from runner import Runner, VARIANTS
from s3a_flow import warp



def colour_metrics(im, ref, insts):
    """fringe / fringe420 / dab_band over the stroke edge bands, computed per instance crop
    (crop bounds aligned to even pixels so that the simulated 4:2:0 grid matches the frame grid)."""
    g1, g2, dd = [], [], []
    H, W = im.shape[:2]
    for it in insts:
        x0, y0, x1, y1 = it['bbox']
        X0, Y0 = max(0, x0 - 2) // 2 * 2, max(0, y0 - 2) // 2 * 2
        X1, Y1 = min(W, x1 + 2) // 2 * 2, min(H, y1 + 2) // 2 * 2
        if X1 - X0 < 4 or Y1 - Y0 < 4:
            continue
        b = np.zeros((Y1 - Y0, X1 - X0), bool)
        bm = it['_c'].setdefault('band', None)
        if bm is None:
            bm = it['_c']['band'] = band_mask(it['mask'], 2)
        hh, ww = min(y1, Y1) - y0, min(x1, X1) - x0
        b[y0 - Y0:y0 - Y0 + hh, x0 - X0:x0 - X0 + ww] = bm[:hh, :ww]
        if not b.any():
            continue
        c = im[Y0:Y1, X0:X1]
        g1.append(_abg(bgr2lab(c), b)); g2.append(_abg(bgr2lab(yuv420(c)), b))
        rl = it['_c'].get(('reflab', id(ref)))
        if rl is None:
            rl = it['_c'][('reflab', id(ref))] = bgr2lab(ref[Y0:Y1, X0:X1])
        dd.append(np.abs(bgr2lab(c)[..., 1:] - rl[..., 1:]).sum(-1)[b])
    if not g1:
        return np.nan, np.nan, np.nan
    cat = lambda L: float(np.concatenate(L).mean())
    return cat(g1), cat(g2), cat(dd)


def _abg(lab, band):
    e = 0
    for c in (1, 2):
        gx = cv2.Sobel(lab[..., c], cv2.CV_32F, 1, 0, ksize=3); gy = cv2.Sobel(lab[..., c], cv2.CV_32F, 0, 1, ksize=3)
        e = e + np.sqrt(gx ** 2 + gy ** 2)
    return e[band]


def yuv420(im):
    y = cv2.cvtColor(im, cv2.COLOR_BGR2YCrCb)
    H, W = y.shape[:2]
    for c in (1, 2):
        y[..., c] = cv2.resize(cv2.resize(y[..., c], (W // 2, H // 2), interpolation=cv2.INTER_AREA), (W, H),
                               interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(y, cv2.COLOR_YCrCb2BGR)


def contrast(L, it):
    x0, y0, x1, y1 = it['bbox']; m = it['mask']
    ins = np.zeros(m.shape, np.uint8)
    cv2.fillPoly(ins, [np.round(it['quad'] - [x0, y0]).astype(np.int32)], 1)
    bg = (ins > 0) & ~(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    Lc = L[y0:y1, x0:x1]
    if m.sum() < 3 or bg.sum() < 3:
        return np.nan
    return float(Lc[m].mean() - Lc[bg].mean())


CROP_T = 45
READ_EVERY = 3     # readability is scored on every 3rd frame (the gate itself still runs every frame)


def job(args):
    style, video, variants, tag = args
    cv2.setNumThreads(4)
    mdir = os.path.join(WORK, 'metrics' + tag)
    out_i = os.path.join(mdir, '%s__%s__inst.csv.gz' % (style, video))
    if os.path.exists(out_i):
        return args[:2]
    R = Runner(style, video, variants=variants)
    prev_orig = None
    rows_i, rows_f, rows_s = [], [], []
    prev = {}
    max_t = int(os.environ.get('EVAL_MAX_T', 10 ** 9))   # debugging / profiling only
    for fr in R.frames():
        if fr['t'] >= max_t:
            break
        t, orig, insts, outs = fr['t'], fr['orig'], fr['insts'], fr['outs']
        styl0 = fr['base']['T0']
        H, W = orig.shape[:2]
        qin = np.zeros((H, W), np.uint8)
        for it in insts:
            q = np.round(order_quad(it['quad'])).astype(np.int32)
            cv2.fillPoly(qin, [q], 1)
        # outside region: farther than 0.3 * (max text height in frame) from every kept quad
        if qin.any():
            dist = cv2.distanceTransform((1 - qin).astype(np.uint8), cv2.DIST_L2, 3)
            outside = dist > 0.3 * max(max(it['h'] for it in insts), 10)
        else:
            outside = np.ones((H, W), bool)
        inside = qin > 0
        # half-resolution flow / occlusion for the temporal metric
        if t > 0:
            hw = (W // 2, H // 2)
            bwh = cv2.resize(R.bw(t - 1), hw, interpolation=cv2.INTER_AREA) / 2.0
            occh = cv2.resize(fr['occ'].astype(np.uint8), hw, interpolation=cv2.INTER_NEAREST) > 0
            insh = cv2.resize(qin, hw, interpolation=cv2.INTER_NEAREST) > 0
            validh = ~occh
            # pixels where the flow is unreliable (occluded, or the original itself does not align): temporal
            # smoothing should leave them alone -> deviation there from the un-smoothed variant = ghosting proxy
            err = np.abs(orig.astype(np.float32) - fr['bwarp'](prev_orig).astype(np.float32)).mean(-1)
            unrel = (fr['occ'] | (err > 20)).astype(np.uint8)
        if t == CROP_T:   # crops of every instance for the comparison figures
            cr = {}
            for it in insts:
                for nm, im in [('ORIG', orig)] + list(outs.items()):
                    cr['%d|%s' % (it['tid'], nm)] = crop_quad(im, it['quad'], out_h=72, pad=0.25)
            np.savez_compressed(os.path.join(WORK, 'crops' + tag, '%s__%s.npz' % (style, video)), **cr)
        # readability: every READ_EVERY-th frame, all variant outputs + original in one recognition batch
        if t % READ_EVERY == 0 and insts:
            names = ['ORIG'] + list(outs)
            ims = [orig] + [outs[v] for v in outs]
            crops = [crop_quad(im, it['quad']) for im in ims for it in insts]
            rec = recognize(crops)
            k = 0
            for nm in names:
                for it in insts:
                    r = rec[k]; k += 1
                    rows_i.append(dict(style=style, video=video, variant=nm, t=t, tid=it['tid'], ned=ned(r[0], it['ref']),
                                       exact=int(norm_text(r[0]) == norm_text(it['ref'])), score=r[1],
                                       alpha=fr['alpha'].get(nm, {}).get(it['tid'], np.nan), h=it['h'], valid=it['valid']))
            # style descriptors on T0 base
            L0, Ls = luma(orig), luma(styl0)
            labs = bgr2lab(styl0)
            hf = np.abs(Ls - cv2.GaussianBlur(Ls, (0, 0), 1.5))
            chroma = np.sqrt(labs[..., 1] ** 2 + labs[..., 2] ** 2)
            hf_o = np.abs(L0 - cv2.GaussianBlur(L0, (0, 0), 1.5))
            rows_s.append(dict(style=style, video=video, t=t, hf=float(hf[outside].mean()), chroma=float(chroma[outside].mean()),
                               hf_orig=float(hf_o[outside].mean()), L_std=float(Ls[outside].std())))
            for it in insts:
                co, cs = contrast(L0, it), contrast(Ls, it)
                rows_s.append(dict(style=style, video=video, t=t, tid=it['tid'], c_orig=co, c_styl=cs))
        out_u8 = outside.astype(np.uint8); in_u8 = inside.astype(np.uint8)
        for nm, im in [('ORIG', orig)] + list(outs.items()):
            d = cv2.absdiff(im, styl0)
            fg, fg420, dab = colour_metrics(im, styl0, insts) if t % READ_EVERY == 0 else (np.nan, np.nan, np.nan)
            row = dict(style=style, video=video, variant=nm, t=t, n_inst=len(insts),
                       d_out=float(np.mean(cv2.mean(d, mask=out_u8)[:3])) if out_u8.any() else np.nan,
                       d_in=float(np.mean(cv2.mean(d, mask=in_u8)[:3])) if in_u8.any() else np.nan,
                       fringe=fg, fringe420=fg420, dab_band=dab, ms=fr['ms'].get(nm, 0.0))
            base_nm = 'T0_' + nm.split('_')[1] if '_' in nm else None
            if t > 0 and base_nm and base_nm != nm and base_nm in outs and nm.split('_')[0] in ('T2', 'T12', 'L', 'Lh', 'Lq') and unrel.any():
                row['ghost'] = float(np.mean(cv2.mean(cv2.absdiff(im, outs[base_nm]), mask=unrel)[:3]))
                row['unrel_frac'] = float(unrel.mean())
            imh = cv2.resize(im, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            if t > 0 and nm in prev:
                e = np.abs(imh.astype(np.float32) - warp(prev[nm], bwh).astype(np.float32)).mean(-1)
                row['tw_all'] = float(e[validh].mean())
                row['tw_txt'] = float(e[validh & insh].mean()) if (validh & insh).any() else np.nan
            rows_f.append(row)
            prev[nm] = imh
        prev_orig = orig
    pd.DataFrame(rows_f).to_csv(os.path.join(mdir, '%s__%s__frame.csv.gz' % (style, video)), index=False)
    pd.DataFrame(rows_s).to_csv(os.path.join(mdir, '%s__%s__style.csv.gz' % (style, video)), index=False)
    pd.DataFrame(rows_i).to_csv(out_i, index=False)
    return args[:2]


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--procs', type=int, default=4)
    ap.add_argument('--styles', nargs='*'); ap.add_argument('--videos', nargs='*')
    ap.add_argument('--variants', nargs='*', default=list(VARIANTS))
    ap.add_argument('--tag', default='', help="suffix of the metrics/crops folders, e.g. '_lai'")
    a = ap.parse_args()
    seed_all()
    os.makedirs(os.path.join(WORK, 'metrics' + a.tag), exist_ok=True); os.makedirs(os.path.join(WORK, 'crops' + a.tag), exist_ok=True)
    jobs = [(s, v, a.variants, a.tag) for s in (a.styles or styles()) for v in (a.videos or videos())]
    with Pool(a.procs) as p:
        for r in p.imap_unordered(job, jobs):
            print('eval', r, flush=True)
