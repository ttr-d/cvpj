"""Sequential per-(style, video) renderer of all method variants (used by evaluation, figures and videos).

Variant names:  <T>_<M>[g][s]
  T  in T0 (AesFA), S0 / S1 (AesFA + learned high-frequency skips, src/hfskip.py, two checkpoints; no detector needed), T1 (EMA instance-norm stats), T2 (T0 + output motion-compensated EMA), T12 (T1 + T2),
     L (T0 + blind temporal-consistency network of Lai et al. 2018, applied after the repair; src/lai.py),
     Lh / Lq / L3: the same network run at 1/2 / 1/4 / 1/3 resolution (L3 = 360x640 for 1080p input, the release
     model_input_size), its correction upsampled onto the full-res frame
     S0L* / S1L* (e.g. S0L3): the S0 / S1 learned-skip base instead of T0, then the same Lai filter after the repair
  M  in M0 (no repair), M2, M3, M4;  g = readability-gated;  s = per-style tuned parameters (else generic)
"""
import os, sys, time
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from s3a_flow import load_flow, warp, occlusion
from s3b_tracks import load_masks
import methods
cv2.setNumThreads(4)

VARIANTS = (['T0_M0', 'T0_M2', 'T0_M2g', 'T0_M3', 'T0_M3g', 'T0_M4', 'T0_M4g', 'T0_M2gs', 'T0_M3gs', 'T0_M4gs']
            + ['%s_%s' % (T, M) for T in ('T1', 'T2', 'T12') for M in ('M0', 'M2g', 'M3g', 'M4g')])


LAI_SCALE = {'L': 1.0, 'Lh': 0.5, 'Lq': 0.25, 'L3': 1 / 3}
HF_STAGES = ('S0', 'S1')     # learned-skip stylisations (src/hfskip.py): base frames aesfa_S0 / aesfa_S1


def split_T(Tm):
    """'S0L3' -> ('S0', 'L3'): learned-skip base followed by Lai; any other T -> (T, T)."""
    return (Tm[:2], Tm[2:]) if Tm[:2] in HF_STAGES and Tm[2:] in LAI_SCALE else (Tm, Tm)


def parse(v):
    T, M = v.split('_')
    return T, M[:2], 'g' in M[2:], 's' in M[2:]


def params_for(best, meth, style, per_style):
    if meth == 'M0':
        return None
    return best[meth]['per_style'][style] if per_style else best[meth]['generic']


def gate_for(best, meth, style, per_style):
    e = best['gate_enter'][meth]['per_style'][style] if per_style else best['gate_enter'][meth]['generic']
    e = min(float(e), 1.0)
    return {'enter': e, 'exit': min(1.0, e + 0.1) if e < 1.0 else 1.01}


class Runner:
    def __init__(self, style, video, variants=VARIANTS, best=None):
        self.style, self.video, self.variants = style, video, list(variants)
        self.best = best or jload(os.path.join(WORK, 'best_params.json'))
        T = jload(os.path.join(WORK, 'tracks', video + '.json'))
        self.n = T['n']
        self.tracks = {tr['id']: tr for tr in T['tracks'] if tr['keep']}
        self.fw, self.bw, _ = load_flow(video)
        self.gates = {}; self.t2 = {}
        for v in self.variants:
            Tm, M, g, s = parse(v)
            if g:
                self.gates[v] = methods.Gate(gate_for(self.best, M, style, s))
            if Tm in ('T2', 'T12'):
                self.t2[v] = methods.T2()
            if split_T(Tm)[1] in LAI_SCALE:
                from lai import LaiFilter
                self.lai = getattr(self, 'lai', {}); self.lai[v] = LaiFilter(scale=LAI_SCALE[split_T(Tm)[1]])

    def insts(self, t, masks):
        out = []
        for tid, (bb, m, dark, valid) in masks.items():
            q = np.array(self.tracks[tid]['frames'][str(t)], np.float32)
            out.append({'tid': tid, 'bbox': bb, 'mask': m, 'dark': dark, 'valid': valid, 'quad': q,
                        'h': quad_hw(q)[0], 'alpha': 1.0, 'ref': self.tracks[tid]['ref'], '_c': {}})
        return out

    def frames(self):
        """yields dict per frame: t, orig, base {T0,T1}, insts, outs{variant: img}, base_rec{T: {tid:(txt,score)}},
        alpha{variant:{tid:a}}, ms{variant: repair ms}, occ (frame t occlusion for t-1->t), bwarp(fn)"""
        for t in range(self.n):
            orig = imread(frame_path('orig', self.video, t))
            base = {'T0': imread(frame_path('aesfa_T0', self.video, t, self.style))}
            if any(parse(v)[0] in ('T1', 'T12') for v in self.variants):
                base['T1'] = imread(frame_path('aesfa_T1', self.video, t, self.style))
            for hs in HF_STAGES:
                if any(split_T(parse(v)[0])[0] == hs for v in self.variants):
                    base[hs] = imread(frame_path('aesfa_' + hs, self.video, t, self.style))
            masks = load_masks(self.video, t)
            insts = self.insts(t, masks)
            # readability of the un-repaired stylised frames (used by the gate)
            base_rec = {}
            for bt, im in base.items():
                rr = recognize([crop_quad(im, it['quad']) for it in insts])
                base_rec[bt] = {it['tid']: r for it, r in zip(insts, rr)}
            if t > 0:
                bwf = self.bw(t - 1); fwf = self.fw(t - 1)
                occ = occlusion(bwf, fwf)               # at frame t, looking back to t-1
                bwarp = lambda im, f=bwf: warp(im, f)
                a_map = methods.t2_alpha(orig, bwarp(self.prev_orig), occ)
            else:
                occ, bwarp, a_map = None, None, None
            outs, alpha, ms = {}, {}, {}
            for v in self.variants:
                Tm, M, g, s = parse(v)
                Tb, Tl = split_T(Tm)
                bt = 'T1' if Tm in ('T1', 'T12') else Tb if Tb in HF_STAGES else 'T0'
                its = [dict(it) for it in insts]
                if g:
                    for it in its:
                        it['alpha'] = self.gates[v](it['tid'], 1 - ned(base_rec[bt][it['tid']][0], it['ref']))
                alpha[v] = {it['tid']: it['alpha'] for it in its}
                t0 = time.perf_counter()
                out = methods.repair(M, orig, base[bt], its, params_for(self.best, M, self.style, s))
                if v in self.t2:
                    if bwarp is not None:
                        self.t2[v].set_warped_prev(bwarp)
                    out = self.t2[v](out, a_map)
                if Tl in LAI_SCALE:
                    out = self.lai[v](orig, out)
                ms[v] = 1e3 * (time.perf_counter() - t0)
                outs[v] = out
            self.prev_orig = orig
            yield dict(t=t, orig=orig, base=base, insts=insts, outs=outs, base_rec=base_rec, alpha=alpha, ms=ms,
                       occ=occ, bwarp=bwarp)
