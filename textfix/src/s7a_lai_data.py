"""Training data for the blind temporal-consistency network (Lai et al. 2018), no test frames.

real : frames of the 6 source videos OUTSIDE the evaluation clips (clip window +/- 10 frames excluded), native
       resolution, each video stylised by AesFA (T0) with 3 of the 6 styles (fixed seed).
       -> work/lai/real/{video}/orig/%04d.png, work/lai/real/{video}/{style}/%04d.png, work/lai/real/index.json
synth: COCO val2017 images moved by a smooth random similarity transform (7 frames, 384x384), stylised by AesFA
       with one random style; the flow between any two frames is known exactly from the stored matrices.
       -> work/lai/synth/%04d/{orig,styl}_%d.png, work/lai/synth/index.json
"""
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
        return to_bgr(G.forward_test(E.forward_test(to_tensor(bgr, dev), 'content'), codes[st]))
    return run


def real(sty, rng):
    clips = jload(os.path.join(WORK, 'clips.json'))
    index = {}
    for v in videos():
        c = clips[v]
        keep = [i for i in range(c['n_frames_video']) if not (c['start'] - MARGIN <= i < c['end'] + MARGIN)]
        sts = sorted(rng.sample(styles(), 3))
        d = os.path.join(LAI, 'real', v)
        cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, v + '.mp4'))
        i = 0; kept = []
        while True:
            ok, im = cap.read()
            if not ok:
                break
            if i in keep:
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
    jsave(index, os.path.join(LAI, 'real', 'index.json'))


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
    seed_all()
    rng = random.Random(0)
    sty = styliser()
    real(sty, rng)
    synth(sty, rng)
