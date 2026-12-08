"""Stage 1a: keyframe text detection+recognition on the ORIGINAL videos, clip selection, PNG frame extraction.

Every KEY_EVERY-th frame of the full video is run through RapidOCR (det+rec). The clip of CLIP_LEN frames
(start aligned to KEY_EVERY) with the most confident, non-trivial text is extracted as PNG frames.
"""
import os, sys, argparse
from multiprocessing import Pool
import numpy as np, cv2
sys.path.insert(0, os.path.dirname(__file__))
from common import *


def detect_video(v):
    out = os.path.join(WORK, 'det_full', v + '.json')
    if os.path.exists(out):
        return v
    from rapidocr import RapidOCR
    ocr = RapidOCR(params={'Global.log_level': 'error',
                           'EngineConfig.onnxruntime.intra_op_num_threads': 4})
    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, v + '.mp4'))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); fps = cap.get(cv2.CAP_PROP_FPS)
    keys = {}
    for i in range(n):
        ok, im = cap.read()
        if not ok:
            break
        if i % KEY_EVERY:
            continue
        r = ocr(im)
        dets = []
        if r.boxes is not None:
            for b, t, s in zip(r.boxes, r.txts, r.scores):
                dets.append({'quad': np.asarray(b).tolist(), 'text': t, 'score': float(s)})
        keys[i] = dets
    jsave({'video': v, 'n_frames': i + 1, 'fps': fps,
           'w': int(cap.get(3)), 'h': int(cap.get(4)), 'keys': keys}, out)
    return v


def good(d):
    h, w = quad_hw(d['quad'])
    return d['score'] >= 0.85 and len(norm_text(d['text'])) >= 2 and h >= 10


def choose_clip(info):
    n = info['n_frames']
    keys = {int(k): v for k, v in info['keys'].items()}
    best, best_s = 0, -1
    for s in range(0, max(1, n - CLIP_LEN + 1), KEY_EVERY):
        sc = sum(sum(good(d) for d in keys.get(k, [])) for k in range(s, min(n, s + CLIP_LEN), KEY_EVERY))
        if sc > best_s:
            best, best_s = s, sc
    return best, min(n, best + CLIP_LEN), best_s


def extract(v, s, e):
    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, v + '.mp4'))
    cap.set(cv2.CAP_PROP_POS_FRAMES, s)
    for i in range(s, e):
        ok, im = cap.read()
        assert ok, (v, i)
        p = frame_path('orig', v, i - s)
        if not os.path.exists(p):
            imwrite(p, im)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--procs', type=int, default=6)
    ap.add_argument('--rechoose', action='store_true',
                    help='run keyframe OCR and choose new clips even if work/clips.json exists')
    a = ap.parse_args()
    vs = videos()
    with Pool(a.procs) as pool:     # keyframe OCR (cached): s3b builds its text tracks from it
        for v in pool.imap_unordered(detect_video, vs):
            print('detected', v, flush=True)
    cj = os.path.join(WORK, 'clips.json')
    if os.path.exists(cj) and not a.rechoose:
        # the evaluation clips are fixed (committed clips.json): only extract their frames
        clips = jload(cj)
        for v in vs:
            extract(v, clips[v]['start'], clips[v]['end'])
            print('extracted', v, clips[v]['start'], clips[v]['end'], flush=True)
        sys.exit(0)
    clips = {}
    for v in vs:
        info = jload(os.path.join(WORK, 'det_full', v + '.json'))
        s, e, sc = choose_clip(info)
        extract(v, s, e)
        clips[v] = {'start': s, 'end': e, 'score': sc, 'fps': info['fps'], 'w': info['w'], 'h': info['h'],
                    'n_frames_video': info['n_frames']}
        print(v, clips[v], flush=True)
    jsave(clips, os.path.join(WORK, 'clips.json'))
