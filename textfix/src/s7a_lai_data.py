"""Training data for the blind temporal-consistency network (Lai et al. 2018), no test frames.

real : frames of the 6 source videos OUTSIDE the evaluation clips (clip window +/- 10 frames excluded), native
       resolution, each video stylised by AesFA (T0) with 3 of the 6 styles (fixed seed).
       -> work/lai/real/{video}/orig/%04d.png, work/lai/real/{video}/{style}/%04d.png, work/lai/real/index.json
synth: COCO val2017 images moved by a smooth random similarity transform (7 frames, 384x384), stylised by AesFA
       with one random style; the flow between any two frames is known exactly from the stored matrices.
       -> work/lai/synth/%04d/{orig,styl}_%d.png, work/lai/synth/index.json

All video files under <repo>/video/ (any sub-folder) are used; --extra-videos DIR adds folders elsewhere;
--styles-per-video 6 stylises every video with all styles (default 3 = the report setting).
--height H (e.g. 360 or 720): real frames are first resized to H lines and THEN stylised by AesFA at that size,
exactly as the phone will run it (brush-stroke size relative to the scene depends on the input resolution).
Output goes to work/lai_<H>p/real; the synthetic set (384x384, resolution-independent) is reused from work/lai/synth.
    python src/s7a_lai_data.py                 # native resolution (what the report used) + synthetic
    python src/s7a_lai_data.py --height 360    # work/lai_360p/real
"""
import argparse
import os, sys, glob, random
import numpy as np, cv2, torch
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from aesfa_compat import load_aesfa
from s2_stylize import load_style, to_tensor, to_bgr

LAI = os.path.join(WORK, 'lai')
MARGIN = 10
SEQ = 7
N_SYNTH = 400
SYN = 384


def styliser(dev='cuda'):
    E, S, G = load_aesfa(device=dev)
    codes = {}

    @torch.no_grad()
    def run(bgr, st):
        if st not in codes:
            codes[st] = S.forward_test(load_style(st, dev), 'style')
        # AesFA's octave convolutions halve the image 3 times: H and W must be multiples of 8. Other sizes
        # (e.g. a 666-pixel-wide frame) are reflect-padded for the network and cropped back afterwards.
        H, W = bgr.shape[:2]; ph, pw = (-H) % 8, (-W) % 8
        x = cv2.copyMakeBorder(bgr, 0, ph, 0, pw, cv2.BORDER_REFLECT_101) if (ph or pw) else bgr
        out = to_bgr(G.forward_test(E.forward_test(to_tensor(x, dev), 'content'), codes[st]))
        return np.ascontiguousarray(out[:H, :W])
    return run


def real(sty, rng, height=0, out=None, extra=None, n_styles=3, max_extra=600):
    clips = jload(os.path.join(WORK, 'clips.json'))
    index = {}
    # sources: the evaluation videos first (same order/style draw as the report run), then EVERY other video file
    # under <repo>/video/ (all sub-folders, e.g. a whole DSText download) and under --extra-videos folders.
    # Evaluation videos: only frames outside their evaluation clip (+/- MARGIN). Others: first max_extra frames.
    # Same file name twice (e.g. a DSText copy that also contains Video_119_1_9.mp4) -> used once.
    srcs = [(v, os.path.join(VIDEO_DIR, v + '.mp4')) for v in videos() if v in clips]
    seen = set(v for v, _ in srcs)
    roots = [os.path.join(FINAL, 'video')] + ([extra] if isinstance(extra, str) else list(extra or []))
    for folder in roots:
        for f in sorted(glob.glob(os.path.join(folder, '**', '*.*'), recursive=True)):
            name = os.path.splitext(os.path.basename(f))[0]
            if not f.lower().endswith(('.mp4', '.mov', '.m4v', '.avi', '.mkv')) or name in seen:
                continue
            seen.add(name); srcs.append((name, f))
    print('training videos: %d (%d evaluation videos, test clips excluded)' % (len(srcs), sum(v in clips for v, _ in srcs)), flush=True)
    for v, path in srcs:
        if v in clips:
            c = clips[v]
            keep = set(i for i in range(c['n_frames_video']) if not (c['start'] - MARGIN <= i < c['end'] + MARGIN))
        else:
            keep = set(range(max_extra))     # first max_extra frames of an extra video
        sts = sorted(rng.sample(styles(), min(n_styles, len(styles()))))
        d = os.path.join(out or os.path.join(LAI, 'real'), v)
        cap = cv2.VideoCapture(path)
        i = 0; kept = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            if i > max(keep):
                break
            if i in keep:
                if height and min(im.shape[:2]) != height:     # short side -> height (portrait phone videos too)
                    f = height / min(im.shape[:2])
                    im = cv2.resize(im, (int(round(im.shape[1] * f / 2)) * 2, int(round(im.shape[0] * f / 2)) * 2), interpolation=cv2.INTER_AREA)
                po = os.path.join(d, 'orig', '%04d.png' % i)
                if not os.path.exists(po):
                    imwrite(po, im, level=3)
                for st in sts:
                    ps = os.path.join(d, st, '%04d.png' % i)
                    if not os.path.exists(ps):
                        imwrite(ps, sty(im, st), level=3)
                kept.append(i)
            i += 1
        # contiguous runs of at least SEQ frames
        runs, cur = [], [kept[0]] if kept else []
        for a, b in zip(kept, kept[1:]):
            if b == a + 1:
                cur.append(b)
            else:
                runs.append(cur); cur = [b]
        if cur:
            runs.append(cur)
        index[v] = {'styles': sts, 'runs': [[r[0], r[-1] + 1] for r in runs if len(r) >= SEQ]}
        print('real', v, len(kept), 'frames', index[v], flush=True)
    jsave(index, os.path.join(out or os.path.join(LAI, 'real'), 'index.json'))


def sim(cx, cy, ang, sc, tx, ty):
    M = cv2.getRotationMatrix2D((cx, cy), ang, sc); M[:, 2] += (tx, ty)
    return np.vstack([M, [0, 0, 1]])


def synth(sty, rng):
    ims = sorted(glob.glob(os.path.join(DATASETS, 'coco_val2017', 'val2017', '*.jpg')))
    ims = rng.sample(ims, N_SYNTH)
    index = []
    for n, p in enumerate(ims):
        im = cv2.imread(p)
        s = 520.0 / min(im.shape[:2])
        im = cv2.resize(im, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        H, W = im.shape[:2]
        st = rng.choice(styles())
        # constant velocity + jitter, around the image centre; frame k = warp(img, A_k) cropped to SYN x SYN
        v = np.array([rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(-0.6, 0.6), rng.uniform(-0.012, 0.012)])
        cx, cy = W / 2, H / 2
        mats = []
        tx = ty = ang = 0.0; sc = 1.0
        for k in range(SEQ):
            j = np.array([rng.gauss(0, 0.7), rng.gauss(0, 0.7), rng.gauss(0, 0.1), rng.gauss(0, 0.002)])
            if k:
                tx += v[0] + j[0]; ty += v[1] + j[1]; ang += v[2] + j[2]; sc *= 1 + v[3] + j[3]
            A = sim(cx, cy, ang, sc, tx, ty)
            A[0, 2] -= cx - SYN / 2; A[1, 2] -= cy - SYN / 2            # crop centre
            mats.append(A.tolist())
        d = os.path.join(LAI, 'synth', '%04d' % n)
        for k, A in enumerate(mats):
            fr = cv2.warpAffine(im, np.array(A)[:2], (SYN, SYN), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            imwrite(os.path.join(d, 'orig_%d.png' % k), fr, level=3)
            imwrite(os.path.join(d, 'styl_%d.png' % k), sty(fr, st), level=3)
        index.append({'dir': '%04d' % n, 'src': os.path.basename(p), 'style': st, 'mats': mats})
        if n % 50 == 0:
            print('synth', n, flush=True)
    jsave(index, os.path.join(LAI, 'synth', 'index.json'))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--height', type=int, default=0, help='0 = native resolution')
    ap.add_argument('--extra-videos', nargs='*', default=None, help='more folders with training videos (searched recursively); everything under <repo>/video/ is always used')
    ap.add_argument('--styles-per-video', type=int, default=3, help='3 = report setting; 6 = every style')
    ap.add_argument('--max-extra-frames', type=int, default=600, help='frames used from each non-evaluation video')
    a = ap.parse_args()
    seed_all()
    rng = random.Random(0)
    sty = styliser()
    if a.height:
        real(sty, rng, a.height, os.path.join(WORK, 'lai_%dp' % a.height, 'real'), a.extra_videos, a.styles_per_video, a.max_extra_frames)
    else:
        real(sty, rng)
        synth(sty, rng)
