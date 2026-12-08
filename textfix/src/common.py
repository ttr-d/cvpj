"""Shared paths, config, IO and small helpers for the text-preservation experiments."""
import os, json, random, glob, re
import numpy as np
import cv2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
FINAL = os.path.dirname(ROOT)
VIDEO_DIR = os.path.join(FINAL, 'video', 'Street_View_Outdoor')
STYLE_DIR = os.path.join(ROOT, 'styles')
WORK = os.path.abspath(os.environ.get('TEXTFIX_WORK') or os.path.join(ROOT, 'work'))   # all generated data (TEXTFIX_WORK overrides)
OUT = os.path.join(ROOT, 'results')        # report, figures, videos
DATASETS = os.path.join(FINAL, 'datasets')
TT_IMG = os.path.join(FINAL, 'AesFA', 'data', 'Images')

SEED = 0
CLIP_LEN = 90          # frames per video clip
KEY_EVERY = 5          # detection/recognition keyframe interval
STYLE_SIZE = 256       # AesFA style input (as in the official test config)


def device():
    """cuda if available, else Apple-GPU (mps), else cpu.  TEXTFIX_DEVICE overrides."""
    import torch
    d = os.environ.get('TEXTFIX_DEVICE')
    if d:
        return d
    if torch.cuda.is_available():
        return 'cuda'
    return 'mps' if torch.backends.mps.is_available() else 'cpu'


def sync(dev):
    """wait for queued GPU work (for timing)."""
    import torch
    if dev == 'cuda':
        torch.cuda.synchronize()
    elif dev == 'mps':
        torch.mps.synchronize()


def seed_all(seed=SEED):
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def videos():
    """evaluation videos. Once clips.json exists (stage s1) the set is fixed to the videos in it, so extra
    training videos copied into video/ (e.g. a full DSText download) never enter the evaluation."""
    vs = sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(VIDEO_DIR, '*.mp4')))
    cj = os.path.join(WORK, 'clips.json')
    if os.path.exists(cj):
        clips = jload(cj); vs = [v for v in vs if v in clips]
    return vs


def styles():
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(STYLE_DIR, '*.jpg')))


def jload(p):
    with open(p, encoding='utf8') as f:
        return json.load(f)


def jsave(obj, p):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, 'w', encoding='utf8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)


def imread(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR)
    if im is None:
        raise FileNotFoundError(p)
    return im  # BGR uint8


def imwrite(p, im, level=1):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    cv2.imwrite(p, im, [cv2.IMWRITE_PNG_COMPRESSION, level])


def frame_path(kind, video, i, style=None):
    """kind: orig | aesfa_T0 | aesfa_T1 | aesfa_S0 | aesfa_S1"""
    if style is None:
        return os.path.join(WORK, 'frames', kind, video, '%04d.png' % i)
    return os.path.join(WORK, 'frames', kind, style, video, '%04d.png' % i)


# ---------- colour ----------
def bgr2lab(im):
    """uint8 BGR -> float32 Lab (L 0..100, a/b ~ -128..127)."""
    return cv2.cvtColor(im.astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)


def lab2bgr(lab):
    out = cv2.cvtColor(lab.astype(np.float32), cv2.COLOR_Lab2BGR)
    return np.clip(out * 255.0 + 0.5, 0, 255).astype(np.uint8)


def luma(im):
    return bgr2lab(im)[..., 0]


# ---------- text ----------
def norm_text(s):
    return re.sub(r'[^0-9a-z]', '', (s or '').lower())


def ned(a, b):
    """normalised edit distance on case-folded alphanumerics (0 = identical)."""
    a, b = norm_text(a), norm_text(b)
    if not a and not b:
        return 0.0
    n, m = len(a), len(b)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[m] / max(n, m)


def order_quad(q):
    """order 4 points tl,tr,br,bl."""
    q = np.asarray(q, np.float32).reshape(4, 2)
    s = q.sum(1); d = np.diff(q, axis=1)[:, 0]
    return np.array([q[np.argmin(s)], q[np.argmin(d)], q[np.argmax(s)], q[np.argmax(d)]], np.float32)


def quad_hw(q):
    q = order_quad(q)
    w = 0.5 * (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3]))
    h = 0.5 * (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1]))
    return float(h), float(w)


def crop_quad(im, q, out_h=48, pad=0.0):
    """perspective-rectify a text quad (optionally padded by pad*height) to height out_h."""
    q = order_quad(q)
    h, w = quad_hw(q)
    if pad:
        c = q.mean(0)
        ex = (q - c)
        # grow along the quad's own axes
        ux = (q[1] - q[0]) / max(np.linalg.norm(q[1] - q[0]), 1e-6)
        uy = (q[3] - q[0]) / max(np.linalg.norm(q[3] - q[0]), 1e-6)
        sx = np.array([-1, 1, 1, -1], np.float32)[:, None]
        sy = np.array([-1, -1, 1, 1], np.float32)[:, None]
        q = q + sx * ux * pad * h + sy * uy * pad * h
        h, w = quad_hw(q)
    ow = int(max(8, round(w * out_h / max(h, 1))))
    dst = np.array([[0, 0], [ow - 1, 0], [ow - 1, out_h - 1], [0, out_h - 1]], np.float32)
    M = cv2.getPerspectiveTransform(q.astype(np.float32), dst)
    return cv2.warpPerspective(im, M, (ow, out_h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def quad_mask(shape, q, grow=0):
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [np.round(order_quad(q)).astype(np.int32)], 1)
    if grow > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    return m.astype(bool)


_OCR = None


def get_ocr():
    """RapidOCR (PP-OCRv6 small det/rec, onnxruntime CPU)."""
    global _OCR
    if _OCR is None:
        from rapidocr import RapidOCR
        _OCR = RapidOCR(params={'Global.log_level': 'error', 'EngineConfig.onnxruntime.intra_op_num_threads': int(os.environ.get('OCR_THREADS', 4))})
    return _OCR


def recognize(crops):
    """batch recognition on already rectified crops -> list of (text, score)."""
    if not crops:
        return []
    res = get_ocr().recognize_txt([np.ascontiguousarray(c) for c in crops])
    return list(zip(res.txts, [float(s) for s in res.scores]))
