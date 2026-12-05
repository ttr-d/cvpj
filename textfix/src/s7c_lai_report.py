"""Experiment 'blind temporal consistency (Lai et al. 2018) after M2g': tables + comparison videos.

Evaluation (writes work/metrics_lai):
    python src/s4_eval.py --variants T0_M0 T0_M2g T2_M2g L_M0 L_M2g --tag _lai --procs 1
Then:
    python src/s7c_lai_report.py            -> results/lai/tables_lai.md, results/videos_lai/*.mp4 (+ *_play.mp4)
"""
import os, sys, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from common import *
import s6_report as R

VARS = ['T0_M0', 'T0_M2g', 'T2_M2g', 'L_M0', 'L_M2g']
R.NAMES.update({'T2_M2g': 'T2 + M2g', 'L_M0': 'Lai (no repair)', 'L_M2g': 'Lai + M2g', 'T0_M2g': 'M2g'})
COLS = [('read', '可读性 1-NED ↑'), ('exact', '词级准确率 ↑'), ('tw_txt', '文字区时间误差 ↓'), ('tw_all', '全帧时间误差 ↓'),
        ('ghost', '重影代理 ↓（光流不可靠区域内相对未平滑版本的偏差）'), ('d_out', '框外差异 d_out ↓（相对 AesFA）'),
        ('d_in', '框内差异 d_in ↓'), ('dab_band', '边缘带 |Δab| ↓'), ('ms', '修复+平滑耗时 ms/帧')]


def tables():
    I, F = R.load('inst', '_lai'), R.load('frame', '_lai')
    I = I.copy(); I['read'] = 1 - I.ned
    fcols = [c for c, _ in COLS if c in F.columns and c not in ('read', 'exact')]
    tab = R.vmean(I, ['variant', 'style'], ['read', 'exact']).join(R.vmean(F, ['variant', 'style'], fcols)).reset_index()
    orig_floor = R.vmean(F[F.variant == 'ORIG'], ['variant'], ['tw_all', 'tw_txt'])
    out = ['# 实验：M2g 之后接盲视频时间一致性网络（Lai et al. 2018，自行训练）', '',
           '均值口径同 tables.md：先视频内平均，再 6 个视频等权平均。原图自身光流对齐误差（下限）：全帧 %.2f，文字区 %.2f。'
           % (orig_floor.tw_all.iloc[0], orig_floor.tw_txt.iloc[0]), '']
    summ = tab[tab.variant.isin(VARS)].groupby('variant')[[c for c, _ in COLS if c in tab.columns]].mean().reindex(VARS)
    out += ['## 总表（6 风格平均）', '', R.fmt(summ), '']
    for c, title in COLS:
        if c in tab.columns:
            out += ['## ' + title, '', R.fmt(R.pivot(tab, c, VARS)), '']
    # per video (mean over styles)
    pv = R.vmean(I, ['variant', 'video'], ['read']).join(R.vmean(F, ['variant', 'video'], ['tw_txt', 'tw_all', 'ghost'])).reset_index()
    pv = pv[pv.variant.isin(VARS)]
    out += ['## 附录：每个视频（风格平均）', '']
    for c in ['read', 'tw_txt', 'tw_all', 'ghost']:
        p = pv.pivot(index='variant', columns='video', values=c).reindex(VARS)
        out += ['### ' + c, '', R.fmt(p), '']
    os.makedirs(os.path.join(OUT, 'lai'), exist_ok=True)
    p = os.path.join(OUT, 'lai', 'tables_lai.md')
    open(p, 'w', encoding='utf-8').write(chr(10).join(out))
    tab.to_csv(os.path.join(OUT, 'lai', 'summary_lai.csv'), index=False)
    print(summ.round(3).to_string())
    return p


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--steps', nargs='*', default=['tables', 'videos'])
    a = ap.parse_args()
    if 'tables' in a.steps:
        print(tables())
    if 'videos' in a.steps:
        vs = videos(); assign = {st: vs[i % len(vs)] for i, st in enumerate(styles())}
        R.videos_out(['ORIG'] + VARS, assign, sub='videos_lai')
