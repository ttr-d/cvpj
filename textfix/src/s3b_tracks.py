"""Stage 1d: text tracks + stroke masks on the ORIGINAL clip frames.

Keyframes (every KEY_EVERY frames) carry RapidOCR det+rec results (from s1). Between keyframes, quads are
propagated with RAFT flow of the original frames (RANSAC affine fit of the flow inside the quad), forward
from the previous observation and backward from the next one, and blended linearly. Keyframe association
is greedy by IoU. The reference text of a track is the recognised string with the largest summed
confidence over its keyframes (recognition on the original = reference answer).
Masks: strokes.stroke_mask on each frame's original luminance.
"""
import os, sys
import numpy as np, cv2
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from strokes import stroke_mask, quad_geometry
from s3a_flow import load_flow

EXT = 2               # frames a track is extended beyond its first/last observation (inside the clip)
IOU_MATCH = 0.3


def poly_iou(a, b):
    a, b = order_quad(a), order_quad(b)
    x0, y0 = np.floor(np.minimum(a.min(0), b.min(0))).astype(int)
    x1, y1 = np.ceil(np.maximum(a.max(0), b.max(0))).astype(int)
    if (x1 - x0) * (y1 - y0) > 4e6:
        return 0.0
    ma = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8); mb = ma.copy()
    cv2.fillPoly(ma, [np.round(a - [x0, y0]).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round(b - [x0, y0]).astype(np.int32)], 1)
    i = (ma & mb).sum(); u = (ma | mb).sum()
    return i / u if u else 0.0


def propagate(q, flow):
    q = order_quad(q)
    H, W = flow.shape[:2]
    x0, y0 = np.clip(np.floor(q.min(0)).astype(int), 0, [W - 1, H - 1])
    x1, y1 = np.clip(np.ceil(q.max(0)).astype(int), 0, [W - 1, H - 1])
    if x1 <= x0 or y1 <= y0:
        return None
    m = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.uint8)
    cv2.fillPoly(m, [np.round(q - [x0, y0]).astype(np.int32)], 1)
    ys, xs = np.nonzero(m)
    if len(xs) < 6:
        return None
    step = max(1, len(xs) // 400)
    xs, ys = xs[::step] + x0, ys[::step] + y0
    src = np.stack([xs, ys], 1).astype(np.float32)
    dst = src + flow[ys, xs]
    A, inl = cv2.estimateAffine2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.5)
    if A is None:
        d = np.median(dst - src, 0)
        return q + d
    return (np.c_[q, np.ones(4)] @ A.T).astype(np.float32)


def in_frame(q, W, H, frac=0.5):
    c = np.clip(q, [0, 0], [W - 1, H - 1])
    area = lambda p: 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], 1)) - np.dot(p[:, 1], np.roll(p[:, 0], 1)))
    return area(c) >= frac * max(area(q), 1e-6)


def build_tracks(v):
    clips = jload(os.path.join(WORK, 'clips.json'))
    info = jload(os.path.join(WORK, 'det_full', v + '.json'))
    s0, n = clips[v]['start'], clips[v]['end'] - clips[v]['start']
    W, H = clips[v]['w'], clips[v]['h']
    fw, bw, _ = load_flow(v)
    from functools import lru_cache
    class _L:
        def __init__(self, f): self.f = lru_cache(maxsize=24)(f)
        def __getitem__(self, t): return self.f(t)
    FW, BW = _L(fw), _L(bw)
    keys = list(range(0, n, KEY_EVERY))
    dets = {k: [d for d in info['keys'].get(str(s0 + k), []) if d['score'] >= 0.5 and quad_hw(d['quad'])[0] >= 8]
            for k in keys}
    tracks, active = [], []
    for k in keys:
        # propagate each active track's last quad to k
        for tr in active:
            q, t = tr['cur'], tr['cur_t']
            while t < k and q is not None:
                q = propagate(q, FW[t]); t += 1
            tr['cur'], tr['cur_t'] = q, k
        pairs = sorted(((poly_iou(tr['cur'], d['quad']) if tr['cur'] is not None else 0, ti, di)
                        for ti, tr in enumerate(active) for di, d in enumerate(dets[k])), reverse=True)
        ut, ud = set(), set()
        for iou, ti, di in pairs:
            if iou < IOU_MATCH or ti in ut or di in ud:
                continue
            ut.add(ti); ud.add(di)
            tr = active[ti]; tr['obs'][k] = dets[k][di]; tr['cur'] = order_quad(dets[k][di]['quad']); tr['missed'] = 0
        nxt = []
        for ti, tr in enumerate(active):
            if ti not in ut:
                tr['missed'] += 1
            (nxt if tr['missed'] <= 1 and tr['cur'] is not None else tracks).append(tr)
        for di, d in enumerate(dets[k]):
            if di not in ud:
                nxt.append({'obs': {k: d}, 'cur': order_quad(d['quad']), 'cur_t': k, 'missed': 0})
        active = nxt
    tracks += active

    out = []
    for tr in tracks:
        K = sorted(tr['obs'])
        score = {}
        for k in K:
            o = tr['obs'][k]; t = norm_text(o['text'])
            if t:
                score.setdefault(t, [0, 0, o['text'], 0]); score[t][0] += o['score']; score[t][1] += 1
                if o['score'] > score[t][3]:
                    score[t][2], score[t][3] = o['text'], o['score']
        if not score:
            continue
        best = max(score, key=lambda t: score[t][0])
        tot, cnt, raw, mx = score[best]
        frames = {}
        for a, b in zip(K[:-1], K[1:]):
            F = {a: order_quad(tr['obs'][a]['quad'])}
            for t in range(a, b):
                F[t + 1] = propagate(F[t], FW[t]) if F[t] is not None else None
            B = {b: order_quad(tr['obs'][b]['quad'])}
            for t in range(b, a, -1):
                B[t - 1] = propagate(B[t], BW[t - 1]) if B[t] is not None else None
            for t in range(a, b + 1):
                w = (t - a) / (b - a)
                if F[t] is not None and B[t] is not None:
                    frames[t] = (1 - w) * F[t] + w * B[t]
                elif F[t] is not None or B[t] is not None:
                    frames[t] = F[t] if F[t] is not None else B[t]
        frames[K[0]] = order_quad(tr['obs'][K[0]]['quad']); frames[K[-1]] = order_quad(tr['obs'][K[-1]]['quad'])
        ext_f = (n - 1 - K[-1]) if K[-1] + KEY_EVERY > n - 1 else EXT
        q = frames[K[-1]]
        for t in range(K[-1], min(n - 1, K[-1] + ext_f)):
            q = propagate(q, FW[t]) if q is not None else None
            if q is not None: frames[t + 1] = q
        q = frames[K[0]]
        for t in range(K[0], max(0, K[0] - EXT), -1):
            q = propagate(q, BW[t - 1]) if q is not None else None
            if q is not None: frames[t - 1] = q
        frames = {t: q for t, q in frames.items() if q is not None and in_frame(q, W, H)}
        hs = [quad_hw(q)[0] for q in frames.values()]
        keep = (len(best) >= 2 and mx >= 0.85 and cnt >= 2 and np.median(hs) >= 10)
        out.append({'ref': raw, 'ref_norm': best, 'ref_score': mx, 'n_obs': len(K), 'n_agree': cnt,
                    'keep': bool(keep), 'h_med': float(np.median(hs)),
                    'frames': {int(t): np.round(q, 2).tolist() for t, q in sorted(frames.items())}})
    for i, tr in enumerate(out):
        tr['id'] = i
    jsave({'video': v, 'n': n, 'W': W, 'H': H, 'tracks': out}, os.path.join(WORK, 'tracks', v + '.json'))
    return v, len(out), sum(t['keep'] for t in out)


def mask_path(v, t):
    return os.path.join(WORK, 'masks', v, '%04d.npz' % t)


def build_masks(v):
    T = jload(os.path.join(WORK, 'tracks', v + '.json'))
    kept = [tr for tr in T['tracks'] if tr['keep']]
    stats = {}
    for t in range(T['n']):
        im = imread(frame_path('orig', v, t)); L = luma(im)
        hp = np.abs(L - cv2.GaussianBlur(L, (0, 0), 1.5))
        d = {}
        for tr in kept:
            q = tr['frames'].get(str(t))
            if q is None:
                continue
            m, inf = stroke_mask(L, q, return_info=True)
            x0, y0, x1, y1 = inf['bbox']
            d['m%d' % tr['id']] = np.packbits(m, axis=None); d['s%d' % tr['id']] = np.array(m.shape)
            d['b%d' % tr['id']] = np.array([x0, y0, x1, y1])
            d['i%d' % tr['id']] = np.array([inf.get('dark', 0), inf['valid'], inf.get('eta', 0), inf.get('frac', 0)], np.float32)
            # background texture of the original around the text (outside dilated strokes, inside quad grown by 0.3h)
            ins = np.zeros(m.shape, np.uint8)
            (_, _, _, _), ql, h, _ = quad_geometry(L.shape, q)
            cv2.fillPoly(ins, [np.round(ql).astype(np.int32)], 1)
            k = max(1, int(round(0.3 * h)))
            ring = cv2.dilate(ins, np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
            sd = cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            bgpx = ring & ~sd
            st = stats.setdefault(tr['id'], {'tex': [], 'valid': [], 'frac': [], 'method': []})
            st['tex'].append(float(hp[y0:y1, x0:x1][bgpx].mean()) if bgpx.any() else 0.0)
            st['valid'].append(bool(inf['valid'])); st['frac'].append(float(inf.get('frac', 0)))
            st['method'].append(inf.get('method', ''))
        os.makedirs(os.path.dirname(mask_path(v, t)), exist_ok=True)
        np.savez_compressed(mask_path(v, t), **d)
    summ = {str(k): {'bg_tex': float(np.median(s['tex'])), 'valid_frac': float(np.mean(s['valid'])),
                     'stroke_frac': float(np.median(s['frac'])),
                     'adaptive_frac': float(np.mean([m == 'adaptive' for m in s['method']]))}
            for k, s in stats.items()}
    jsave(summ, os.path.join(WORK, 'tracks', v + '_maskstats.json'))
    return v


def load_masks(v, t):
    """-> dict tid -> (bbox(x0,y0,x1,y1), bool mask, dark, valid)"""
    d = np.load(mask_path(v, t))
    out = {}
    for k in d.files:
        if k[0] == 'm':
            i = int(k[1:]); sh = tuple(d['s%d' % i])
            m = np.unpackbits(d[k])[:sh[0] * sh[1]].reshape(sh).astype(bool)
            inf = d['i%d' % i]
            out[i] = (tuple(int(x) for x in d['b%d' % i]), m, bool(inf[0]), bool(inf[1]))
    return out


def visualize(v, every=15):
    T = jload(os.path.join(WORK, 'tracks', v + '.json'))
    for t in range(0, T['n'], every):
        im = imread(frame_path('orig', v, t)).copy()
        ov = im.copy()
        for tid, (bb, m, dark, valid) in load_masks(v, t).items():
            x0, y0, x1, y1 = bb
            sub = ov[y0:y1, x0:x1]; sub[m] = (0, 255, 255) if valid else (0, 0, 255)
        im = cv2.addWeighted(im, 0.35, ov, 0.65, 0)
        for tr in T['tracks']:
            q = tr['frames'].get(str(t))
            if q is None:
                continue
            col = (255, 128, 0) if tr['keep'] else (128, 128, 128)
            cv2.polylines(im, [np.round(np.array(q)).astype(np.int32)], True, col, 2)
            if tr['keep']:
                cv2.putText(im, '%d:%s' % (tr['id'], tr['ref_norm']), tuple(np.int32(q[0]) - [0, 4]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        imwrite(os.path.join(OUT, 'mask_check', v, '%04d.png' % t), im, level=3)


def run(v):
    r = build_tracks(v); build_masks(v); visualize(v); return r


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=3)
    with Pool(ap.parse_args().procs) as p:
        for r in p.imap_unordered(run, videos()):
            print('tracks', r, flush=True)
