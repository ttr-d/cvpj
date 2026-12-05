"""One-command reproduction of stages 1-2 (conda env cvpj):

    conda activate cvpj
    cd final/textfix
    python run_all.py            # every step; finished steps are skipped (outputs are cached under work/)

Seeds: common.SEED = 0 (python / numpy / torch, cudnn deterministic). All parameters live in
src/common.py (clip length, keyframe interval, style size), src/methods.py (defaults, gate, T2),
src/s5_tune.py (grids, objective) and src/s2_stylize.py (--t1_m, default 0.9).
"""
import os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ['src/s1_detect.py'],                        # keyframe OCR on originals, clip choice, PNG frames
    ['src/s3a_flow.py'],                         # RAFT flow on original frames
    ['src/s2_stylize.py'],                       # AesFA T0 / T1, all styles x videos
    ['src/s3b_tracks.py'],                       # text tracks, stroke masks, mask visualisations
    ['src/s5_tune.py'],                          # Total-Text: mask check, parameter grids, gate thresholds
    ['src/s4_eval.py', '--procs', '4'],          # all variants x styles x videos -> work/metrics
    ['src/s6_report.py'],                        # tables.md, figures, yuv444p videos
    # --- follow-up experiment: blind temporal consistency network (Lai et al. 2018) after M2g ---
    ['src/s7a_lai_data.py'],                     # training data (non-test frames + COCO synthetic motion)
    ['src/s7b_lai_train.py', '--iters', '20000'],  # train TransformNet (~2-3 h on an RTX 5060)
    ['src/s4_eval.py', '--variants', 'T0_M0', 'T0_M2g', 'T2_M2g', 'L_M0', 'L_M2g', '--tag', '_lai', '--procs', '1'],   # Lai at 1080p needs ~4 GB/process
    ['src/s7c_lai_report.py'],                   # results/lai/tables_lai.md, results/videos_lai
]

if __name__ == '__main__':
    env = dict(os.environ, PYTHONIOENCODING='utf-8')
    for s in STEPS:
        print('>>', ' '.join(s), flush=True)
        subprocess.run([sys.executable] + s, cwd=HERE, env=env, check=True)
