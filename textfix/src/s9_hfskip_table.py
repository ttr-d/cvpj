"""Learned high-frequency skip stages (S0, S1) vs the M2 repair (T0_M2g): result tables.

Reads WORK/metrics<tag>/*__inst.csv.gz and *__frame.csv.gz (s4_eval.py --variants T0_M2g S0_M2g S1_M2g --tag _hf)
and writes results/hfskip/tables_hfskip.md. Averaging as in s6_report: mean within each video first, then every
video weighted equally; the 'mean' column is the mean over styles. Variants or styles not (yet) evaluated
are left out / empty.
  read   = 1 - NED of recognition on the output crop vs. the track reference (every 3rd frame)
  exact  = word accuracy (exact match after case folding, alphanumerics only)
  small  = read on instances with height h < 32 px in that frame
  d_out / d_in = mean |out - AesFA_T0| outside / inside the text quads;  tw_txt / tw_all = temporal error
"""
import os, sys, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

VARIANTS = ['ORIG', 'T0_M2g', 'S0_M2g', 'S1_M2g']
SMALL_H = 32
# team's published 1-NED of T0_M2g (and of the original frames), for a sanity check
PUBLISHED_T0 = {'composition_vii': 0.762, 'grande_jatte': 0.842, 'great_wave': 0.745, 'starry_night': 0.820,
                'the_scream': 0.861, 'water_lilies': 0.845, 'mean': 0.812}
PUBLISHED_ORIG = 0.917


def load(mdirs):
    """inst / frame tables of every finished (style, video) job (the inst file is written last), over one or
    more metrics folders (e.g. _hf for T0/S0 and _hf_s1 for S1). A (variant, style, video) already loaded from an
    earlier folder is not taken again (ORIG appears in every folder)."""
    if isinstance(mdirs, str):
        mdirs = [mdirs]
    I, F = [], []
    seen = set()
    for fi in [f for md in mdirs for f in sorted(glob.glob(os.path.join(md, '*__inst.csv.gz')))]:
        ff = fi.replace('__inst.csv.gz', '__frame.csv.gz')
        try:
            i, f = pd.read_csv(fi), pd.read_csv(ff)
        except Exception as e:          # e.g. a file still being written by a running s4
            print('skip', os.path.basename(fi), type(e).__name__, e, file=sys.stderr)
            continue
        keys = set(zip(i['variant'], i['style'], i['video'])) | set(zip(f['variant'], f['style'], f['video']))
        dup = keys & seen
        if dup:
            i = i[~pd.Series(list(zip(i['variant'], i['style'], i['video'])), index=i.index).isin(dup)]
            f = f[~pd.Series(list(zip(f['variant'], f['style'], f['video'])), index=f.index).isin(dup)]
        seen |= keys
        I.append(i); F.append(f)
    if not I:
        sys.exit('no finished metrics in %s' % mdirs)
    I = pd.concat(I, ignore_index=True); F = pd.concat(F, ignore_index=True)
    I = I[I.variant.isin(VARIANTS)].copy(); F = F[F.variant.isin(VARIANTS)].copy()
    I['read'] = 1 - I.ned
    I['small'] = np.where(I.h < SMALL_H, I.read, np.nan)
    return I, F


def per_video(I, F):
    """(variant, style, video) means."""
    a = I.groupby(['variant', 'style', 'video'])[['read', 'exact', 'small']].mean()
    b = F.groupby(['variant', 'style', 'video'])[['d_out', 'd_in', 'tw_txt', 'tw_all']].mean()
    return a.join(b, how='outer')


def pivot(pv, col, styles_):
    p = pv[col].groupby(['variant', 'style']).mean().unstack('style')
    p = p.reindex(index=[v for v in VARIANTS if v in p.index], columns=styles_)
    p['mean'] = p.mean(axis=1)
    return p


def fmt(df, nd=3):
    cols = [str(c) for c in df.columns]
    out = ['| ' + ' | '.join([''] + cols) + ' |', '|' + '---|' * (len(cols) + 1)]
    for i, r in df.iterrows():
        out.append('| ' + ' | '.join([str(i)] + ['' if pd.isna(x) else (('%.*f' % (nd, x)) if isinstance(x, float)
                                                                          else str(x)) for x in r.values]) + ' |')
    return '\n'.join(out)


def wins(pv, a, b, styles_):
    """per style: number of videos where variant a has higher 1-NED than b (videos with both)."""
    r = pv['read'].unstack('variant')
    row = {}
    for st in styles_:
        if a not in r or b not in r or st not in r.index.get_level_values('style'):
            row[st] = ''; continue
        x = r.xs(st, level='style')[[a, b]].dropna()
        row[st] = '%d/%d' % ((x[a] > x[b]).sum(), len(x)) if len(x) else ''
    tot = [s for s in row.values() if s]
    row['total'] = '%d/%d' % (sum(int(s.split('/')[0]) for s in tot), sum(int(s.split('/')[1]) for s in tot)) if tot else ''
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', nargs='+', default=['_hf'], help='one or more metrics folder suffixes, e.g. _hf _hf_s1')
    ap.add_argument('--out', default=os.path.join(OUT, 'hfskip', 'tables_hfskip.md'))
    a = ap.parse_args()
    mdir = [os.path.join(WORK, 'metrics' + t) for t in a.tag]
    I, F = load(mdir)
    pv = per_video(I, F)
    styles_ = sorted(pv.index.get_level_values('style').unique())
    nvid = pv.reset_index().groupby('style').video.nunique()
    present = [v for v in VARIANTS if v in pv.index.get_level_values('variant')]
    missing = [v for v in VARIANTS if v not in present]
    L = ['# Learned high-frequency skips (S0, S1) vs. M2 repair (T0_M2g)\n',
         'Source: `%s`. Mean within each video first, then equal weight over videos; `mean` = mean over styles.' % ', '.join(mdir),
         'Videos per style: ' + ', '.join('%s %d' % (s, nvid[s]) for s in styles_) + '.',
         'Variants missing: %s.\n' % (', '.join(missing) or 'none')]
    for col, title in [('read', 'Readability 1-NED'), ('exact', 'Word accuracy (exact)'),
                       ('small', 'Small-text 1-NED (h < %d px)' % SMALL_H), ('d_out', 'd_out (vs. AesFA, outside text)'),
                       ('d_in', 'd_in (vs. AesFA, inside text)'), ('tw_txt', 'tw_txt (temporal error, text)'),
                       ('tw_all', 'tw_all (temporal error, whole frame)')]:
        p = pivot(pv, col, styles_)
        if col == 'read':
            ref = pd.DataFrame([{**{s: PUBLISHED_T0.get(s, np.nan) for s in styles_}, 'mean': PUBLISHED_T0['mean']},
                                {**{s: np.nan for s in styles_}, 'mean': PUBLISHED_ORIG}],
                               index=['T0_M2g (published)', 'ORIG (published)'])
            p = pd.concat([p, ref])
        L += ['## %s\n' % title, fmt(p), '']
    L += ['## Videos where the first variant has higher 1-NED\n',
          fmt(pd.DataFrame([wins(pv, 'S1_M2g', 'T0_M2g', styles_), wins(pv, 'S1_M2g', 'S0_M2g', styles_),
                            wins(pv, 'S0_M2g', 'T0_M2g', styles_)],
                           index=['S1_M2g > T0_M2g', 'S1_M2g > S0_M2g', 'S0_M2g > T0_M2g'])), '']
    L += ['Note: the published values are over all 6 videos per style; with fewer videos (or EVAL_MAX_T) they need '
          'not match.' if (nvid < 6).any() else '']
    txt = '\n'.join(L)
    print(txt)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, 'w', encoding='utf8') as f:
        f.write(txt + '\n')
    print('wrote', a.out)


if __name__ == '__main__':
    main()
