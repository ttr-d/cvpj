"""Aggregate metrics -> markdown report, comparison figures (one per style), yuv444p comparison videos."""
import os, sys, argparse, subprocess, ast
import numpy as np, cv2, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *

SMALL_H = 32        # text height (px) below which an instance counts as "small"
TEX_THR = 2.5       # median |L - blur(L)| of the original background ring above which it counts as "textured"
NAMES = {'ORIG': 'Original', 'T0_M0': 'AesFA (M0)'}


def load(kind, tag=''):
    fs = sorted(glob.glob(os.path.join(WORK, 'metrics' + tag, '*__%s.csv.gz' % kind)))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)


def inst_meta():
    rows = []
    for v in videos():
        T = jload(os.path.join(WORK, 'tracks', v + '.json'))
        ms = jload(os.path.join(WORK, 'tracks', v + '_maskstats.json'))
        for tr in T['tracks']:
            if tr['keep'] and str(tr['id']) in ms:
                rows.append(dict(video=v, tid=tr['id'], h_med=tr['h_med'], bg_tex=ms[str(tr['id'])]['bg_tex'],
                                 ref=tr['ref']))
    m = pd.DataFrame(rows)
    m['size'] = np.where(m.h_med < SMALL_H, 'small', 'large')
    m['bg'] = np.where(m.bg_tex > TEX_THR, 'textured', 'plain')
    return m


def vmean(df, by, cols):
    """mean per video first, then mean over videos (each video weighted equally)."""
    g = df.groupby(list(dict.fromkeys(by + ['video'])))[cols].mean().reset_index()
    return g.groupby(by)[cols].mean()


def fmt(df, nd=3):
    """DataFrame -> markdown table (no tabulate dependency)."""
    if isinstance(df, pd.Series):
        df = df.to_frame()
    df = df.copy()
    idx = [' / '.join(map(str, i)) if isinstance(i, tuple) else str(i) for i in df.index]
    cols = [' / '.join(map(str, c)) if isinstance(c, tuple) else str(c) for c in df.columns]

    def cell(x):
        if isinstance(x, (float, np.floating)):
            return '' if np.isnan(x) else ('%.*f' % (nd, x))
        return str(x)
    out = ['| ' + ' | '.join([str(df.index.name or '')] + cols) + ' |', '|' + '---|' * (len(cols) + 1)]
    for i, (_, r) in zip(idx, df.iterrows()):
        out.append('| ' + ' | '.join([i] + [cell(x) for x in r.values]) + ' |')
    return chr(10).join(out)


def main_tables(I, F):
    I = I.copy(); I['read'] = 1 - I.ned
    r = vmean(I, ['variant', 'style'], ['read', 'exact'])
    f = vmean(F, ['variant', 'style'], ['d_out', 'd_in', 'tw_txt', 'tw_all', 'fringe', 'fringe420', 'dab_band', 'ms'])
    tab = r.join(f).reset_index()
    return tab


def pivot(tab, col, variants):
    p = tab[tab.variant.isin(variants)].pivot(index='variant', columns='style', values=col).reindex(variants)
    p['mean'] = p.mean(1)
    return p


def style_analysis(S, I):
    fr = S[S.tid.isna()].groupby('style')[['hf', 'chroma', 'hf_orig', 'L_std']].mean()
    ins = S[S.tid.notna()].copy()
    ins = ins[ins.c_orig.abs() > 10]
    ins['ret'] = ins.c_styl.abs() / ins.c_orig.abs()
    ins['flip'] = (np.sign(ins.c_styl) != np.sign(ins.c_orig)) & (ins.c_styl.abs() > 3)
    c = ins.groupby('style').agg(contrast_ret=('ret', 'median'), polarity_flip=('flip', 'mean'))
    m0 = I[I.variant == 'T0_M0'].copy(); m0['read'] = 1 - m0.ned
    rd = vmean(m0, ['style'], ['read', 'exact'])
    out = fr.join(c).join(rd)
    # instance-level relation: contrast retention vs readability (all styles pooled)
    j = ins.merge(m0[['style', 'video', 't', 'tid', 'ned']], on=['style', 'video', 't', 'tid'])
    j['rbin'] = pd.cut(j.ret, [0, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 10])
    rel = j.groupby('rbin', observed=True).agg(n=('ned', 'size'), read=('ned', lambda x: 1 - x.mean()))
    sp = out.drop(columns=['exact']).corr(method='spearman')['read'].drop('read')
    return out, rel, sp, j


def figures(I, best_variants, meta):
    """one figure per style: rows = text crops (large/small x plain/textured), cols = methods."""
    cols = ['ORIG', 'T0_M0', 'T0_M2', 'T0_M2g', 'T0_M3', 'T0_M3g', 'T0_M4', 'T0_M4g'] + best_variants
    os.makedirs(os.path.join(OUT, 'figures'), exist_ok=True)
    m0 = I[(I.variant == 'T0_M0') & (I.t == 45)].merge(meta, on=['video', 'tid'])
    paths = []
    for st in styles():
        sel = []
        d = m0[m0['style'] == st]
        for size in ('large', 'small'):
            for bg in ('plain', 'textured'):
                c = d[(d['size'] == size) & (d.bg == bg)].sort_values('ned', ascending=False)
                # one hard (lowest AesFA readability) and one median case per category
                if len(c):
                    sel.append((size, bg, c.iloc[0]))
                if len(c) > 2:
                    sel.append((size, bg, c.iloc[len(c) // 2]))
        rows = []
        for size, bg, r in sel:
            z = np.load(os.path.join(WORK, 'crops', '%s__%s.npz' % (st, r.video)))
            tiles = []
            for v in cols:
                k = '%d|%s' % (r.tid, v)
                if k not in z.files:
                    continue
                im = z[k]
                sc = min(1.0, 300 / im.shape[1]); im = cv2.resize(im, (int(im.shape[1] * sc), int(72 * sc)))
                im = cv2.copyMakeBorder(im, 0, 72 - im.shape[0], 0, 300 - im.shape[1], cv2.BORDER_CONSTANT, value=(40, 40, 40))
                tiles.append(cv2.copyMakeBorder(im, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
            lab = np.full((76, 170, 3), 255, np.uint8)
            cv2.putText(lab, '%s/%s' % (size, bg), (4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
            cv2.putText(lab, r.ref[:18], (4, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 160), 1)
            cv2.putText(lab, r.video[6:13], (4, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 90, 90), 1)
            rows.append(np.concatenate([lab] + tiles, 1))
        if not rows:
            continue
        head = np.full((30, rows[0].shape[1], 3), 255, np.uint8)
        for i, v in enumerate(cols):
            cv2.putText(head, NAMES.get(v, v), (170 + i * 304 + 6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 1)
        fig = np.concatenate([head] + rows, 0)
        p = os.path.join(OUT, 'figures', 'compare_%s.png' % st)
        imwrite(p, fig, level=3); paths.append(p)
    return paths


def videos_out(variants, assign, sub='videos'):
    """2x3 grid at half resolution, H.264 yuv444p CRF 12 master (frames piped losslessly as raw BGR, BT.601 tagged)
    + a yuv420p BT.709 *_play.mp4 copy for players without 4:4:4 support (e.g. Windows Media Player)."""
    import imageio_ffmpeg
    from runner import Runner
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    clips = jload(os.path.join(WORK, 'clips.json'))
    os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    out = []
    for st, v in assign.items():
        R = Runner(st, v, variants=[x for x in variants if x != 'ORIG'])
        H, W = clips[v]['h'] // 2 // 2 * 2, clips[v]['w'] // 2 // 2 * 2
        p = os.path.join(OUT, sub, '%s__%s.mp4' % (st, v))
        cmd = [ff, '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', '%dx%d' % (3 * W, 2 * H),
               '-r', str(clips[v]['fps']), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '12',
               '-pix_fmt', 'yuv444p'] + MASTER_TAGS + [p]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        for fr in R.frames():
            tiles = []
            for x in variants:
                im = fr['orig'] if x == 'ORIG' else fr['outs'][x]
                im = cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA)
                cv2.putText(im, NAMES.get(x, x), (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 4)
                cv2.putText(im, NAMES.get(x, x), (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                tiles.append(im)
            g = np.concatenate([np.concatenate(tiles[:3], 1), np.concatenate(tiles[3:6], 1)], 0)
            proc.stdin.write(np.ascontiguousarray(g).tobytes())
        proc.stdin.close(); proc.wait()
        out.append(p); print('video', p, flush=True)
        print('playable', make_playable(p), flush=True)
    return out


# swscale converts bgr24 -> yuv444p with the BT.601 matrix in limited range; say so in the stream
# (untagged streams get guessed as BT.709 for HD sizes -> colour shift)
MASTER_TAGS = ['-colorspace', 'smpte170m', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv']
MASTER_BSF = 'h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=6:video_full_range_flag=0'


def _ff():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def retag_master(p):
    """lossless remux adding the colour tags to a master written before MASTER_TAGS existed"""
    tmp = p[:-4] + '.retag.mp4'
    subprocess.run([_ff(), '-y', '-loglevel', 'error', '-i', p, '-c', 'copy', '-bsf:v', MASTER_BSF, tmp], check=True)
    os.replace(tmp, p)
    return p


def make_playable(master):
    """yuv420p / H.264 High / BT.709 copy that the Windows built-in players (and browsers) can decode.
    For viewing only: chroma is subsampled, so colour-fringe judgements must use the yuv444p master."""
    q = master[:-4] + '_play.mp4'
    subprocess.run([_ff(), '-y', '-loglevel', 'error', '-i', master,
                    '-vf', 'scale=in_color_matrix=bt601:in_range=tv:out_color_matrix=bt709:out_range=tv,format=yuv420p',
                    '-c:v', 'libx264', '-preset', 'slow', '-crf', '16', '-profile:v', 'high',
                    '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-color_range', 'tv',
                    '-movflags', '+faststart', '-an', q], check=True)
    return q


T0V = ['T0_M0', 'T0_M2', 'T0_M2g', 'T0_M2gs', 'T0_M3', 'T0_M3g', 'T0_M3gs', 'T0_M4', 'T0_M4g', 'T0_M4gs']
TV = ['%s_%s' % (T, M) for M in ('M0', 'M2g', 'M3g', 'M4g') for T in ('T0', 'T1', 'T2', 'T12')]
METRICS = [('read', '可读性 1-NED ↑'), ('exact', '词级准确率 ↑'), ('d_out', '框外差异 d_out ↓'),
           ('d_in', '框内差异 d_in ↓'), ('tw_txt', '文字区时间误差 ↓'), ('tw_all', '全帧时间误差 ↓'),
           ('fringe', '笔画边缘 ab 梯度 ↓'), ('fringe420', '同上（yuv420 往返后）↓'), ('dab_band', '边缘带 |Δab| ↓'),
           ('ms', '修复耗时 ms/帧')]


def write_tables(I, F, S, meta):
    tab = main_tables(I, F)
    L = ['# 自动生成的指标表\n', '均值口径：先在每个视频内对实例-帧（或帧）取平均，再对 6 个视频等权平均。\n']
    orig = I[I.variant == 'ORIG'].copy(); orig['read'] = 1 - orig.ned
    o = vmean(orig, ['style'], ['read', 'exact'])
    L.append('原图（同一裁剪、同一识别器）可读性上限：1-NED = %.3f，词级准确率 = %.3f\n' % (o.read.mean(), o.exact.mean()))
    L.append('## A. 方法 × 风格（T0，无时间处理）\n')
    for col, nm in METRICS:
        L.append('### %s\n' % nm); L.append(fmt(pivot(tab, col, T0V), 3 if col not in ('ms',) else 0) + '\n')
    L.append('## B. 时间稳定（T0/T1/T2/T1+T2）\n')
    for col, nm in [('tw_txt', '文字区时间误差 ↓'), ('tw_all', '全帧时间误差 ↓'), ('read', '可读性 ↑'), ('d_out', '框外差异 d_out（相对 AesFA T0）')]:
        L.append('### %s\n' % nm); L.append(fmt(pivot(tab, col, TV)) + '\n')
    fo = F[F.variant == 'ORIG']
    L.append('原图自身的光流对齐误差（下限参考）：全帧 %.2f，文字区 %.2f\n' % (fo.tw_all.mean(), fo.tw_txt.mean()))
    # breakdown by size / background
    J = I.merge(meta, on=['video', 'tid']); J['read'] = 1 - J.ned
    L.append('## C. 按文字大小 / 背景分解（可读性 1-NED，T0）\n')
    for key in ('size', 'bg'):
        p = vmean(J[J.variant.isin(['ORIG'] + T0V)], ['variant', 'style', key], ['read'])['read'].unstack([key, 'style'])
        p = p.reindex(['ORIG'] + T0V)
        L.append('### 按 %s（风格平均）\n' % key); L.append(fmt(p.T.groupby(level=0).mean().T) + '\n')
        L.append(fmt(p) + '\n')
    # style analysis
    sa, rel, sp, _ = style_analysis(S, I)
    L.append('## D. 风格特征与 AesFA 原输出可读性\n')
    L.append(fmt(sa) + '\n')
    L.append('Spearman 相关（6 种风格，与 read）：\n\n' + fmt(sp.to_frame('rho')) + '\n')
    L.append('实例级：对比度保留率（|风格化笔画-背景 L 差| / |原图差|）分箱 vs AesFA 可读性\n\n' + fmt(rel) + '\n')
    # failure cases: readable in original, unreadable for every T0 method
    piv = J[J.variant.isin(['ORIG'] + T0V)].pivot_table(index=['style', 'video', 't', 'tid'], columns='variant', values='ned')
    hard = piv[(piv['ORIG'] <= 0.2) & (piv[[v for v in T0V]].min(1) >= 0.5)].reset_index().merge(meta, on=['video', 'tid'])
    L.append('## E. 所有方法都失败的实例-帧（原图 NED≤0.2，所有 T0 方法 NED≥0.5）\n')
    tot = piv[(piv['ORIG'] <= 0.2)].reset_index().merge(meta, on=['video', 'tid'])
    L.append('占原图可读实例-帧的比例：%.3f（%d / %d）\n' % (len(hard) / max(len(tot), 1), len(hard), len(tot)))
    for key in ('style', 'size', 'bg'):
        L.append(fmt((hard.groupby(key).size() / tot.groupby(key).size()).to_frame('fail_rate')) + '\n')
    L.append('最常失败的文字实例：\n\n' + fmt(hard.groupby(['video', 'ref', 'size', 'bg']).size().sort_values(ascending=False).head(20).to_frame('n')) + '\n')
    # appendix per video
    L.append('## 附录：每个视频的明细（T0 方法 + T 变体）\n')
    Ii = I.copy(); Ii['read'] = 1 - Ii.ned
    pv = Ii.groupby(['video', 'variant', 'style'])[['read', 'exact']].mean().join(
        F.groupby(['video', 'variant', 'style'])[['d_in', 'd_out', 'tw_txt', 'fringe420']].mean())
    for v in videos():
        L.append('### %s\n' % v)
        x = pv.loc[v].reset_index()
        L.append(fmt(x[x.variant.isin(['ORIG'] + T0V + TV)].pivot(index='variant', columns='style', values='read').reindex(['ORIG'] + list(dict.fromkeys(T0V + TV)))) + '\n')
        L.append(fmt(x[x.variant.isin(T0V + TV)].groupby('variant')[['read', 'exact', 'd_in', 'd_out', 'tw_txt', 'fringe420']].mean()) + '\n')
    with open(os.path.join(OUT, 'tables.md'), 'w', encoding='utf8') as f:
        f.write('\n'.join(L))
    return tab


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--steps', nargs='*', default=['tables', 'figures', 'videos'])
    ap.add_argument('--best', nargs='*'); ap.add_argument('--video_variants', nargs='*', default=['T0_M2g', 'T0_M3g', 'T0_M4g', 'T12_M2g'])
    a = ap.parse_args()
    I, F, S = load('inst'), load('frame'), load('style')
    meta = inst_meta()
    if 'tables' in a.steps:
        tab = write_tables(I, F, S, meta)
        tab.to_csv(os.path.join(OUT, 'summary_by_style.csv'), index=False)
        print(tab.groupby('variant')[['read', 'exact', 'd_out', 'd_in', 'tw_txt', 'fringe', 'fringe420']].mean().round(3))
    best = [b for b in (a.best or ['T0_M2g'])]
    if 'figures' in a.steps:
        print(figures(I, [], meta))
    if 'videos' in a.steps:
        vs = videos(); assign = {st: vs[i % len(vs)] for i, st in enumerate(styles())}
        videos_out(['ORIG', 'T0_M0'] + a.video_variants, assign)
    if 'playable' in a.steps:     # existing masters only: add colour tags + write the *_play.mp4 copies
        import glob
        for m in sorted(glob.glob(os.path.join(OUT, 'videos', '*.mp4'))):
            if m.endswith('_play.mp4'):
                continue
            retag_master(m); print('playable', make_playable(m), flush=True)
