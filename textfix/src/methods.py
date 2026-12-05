"""Repair methods. Common interface:

    out = repair(method, orig, styl, insts, P)

orig, styl: uint8 BGR full frames (original / AesFA output). insts: list of dicts with
  bbox (x0,y0,x1,y1), mask (bool, bbox-sized stroke mask from the ORIGINAL), dark (original polarity:
  text darker than background), valid (mask passed sanity checks), quad (4x2, frame coords), h (text height),
  alpha (repair strength 0..1, 1 for un-gated).
Only pixels inside each instance's bbox can change. M2/M3 only change pixels inside the (dilated,
feathered) stroke mask; M2 only changes L.
"""
import numpy as np, cv2
from common import bgr2lab, lab2bgr, order_quad
from strokes import feather

DEFAULTS = {
    'M2': {'k': 1.0, 'sig_rel': 0.3, 'dil': 1, 'fea': 1.0},
    'M3': {'cmin': 25.0, 'tau': 0.5, 'dil': 1, 'fea': 1.0, 'chroma': 'keep'},
    'M4': {'r': 4, 'eps': 1e-2, 'grow': 0.2},
}


def _c(it, key, fn):
    """per-instance cache of quantities that depend only on the ORIGINAL frame (shared across variants)."""
    c = it.setdefault('_c', {})
    if key not in c:
        c[key] = fn()
    return c[key]


def _inside(shape, quad, x0, y0, grow=0):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round(order_quad(quad) - [x0, y0]).astype(np.int32)], 1)
    if grow > 0:
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
    return m > 0


def _contrast(Ls, mask, inside):
    bg = inside & ~(cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0)
    if mask.sum() < 3 or bg.sum() < 3:
        return 0.0, None, None
    return float(Ls[mask].mean() - Ls[bg].mean()), mask, bg


def m2(orig, out, it, P):
    x0, y0, x1, y1 = it['bbox']; m = it['mask']
    lab_s = bgr2lab(out[y0:y1, x0:x1])
    Ls = lab_s[..., 0]
    sig = max(0.8, P['sig_rel'] * it['h'])
    hp_o = _c(it, ('hp', sig), lambda: (lambda Lo: Lo - cv2.GaussianBlur(Lo, (0, 0), sig))(bgr2lab(orig[y0:y1, x0:x1])[..., 0]))
    inside = _c(it, 'inside', lambda: _inside(m.shape, it['quad'], x0, y0))
    c_s, _, _ = _contrast(Ls, m, inside)
    sgn_o = -1.0 if it['dark'] else 1.0
    k = P['k']
    if c_s * sgn_o < -3.0:          # stylised polarity reversed w.r.t. the original
        k = -k
    L_new = cv2.GaussianBlur(Ls, (0, 0), sig) + k * hp_o
    w = _c(it, ('fe', P['dil'], P['fea']), lambda: feather(m, P['dil'], P['fea'])) * it['alpha']
    lab_s[..., 0] = np.clip((1 - w) * Ls + w * L_new, 0, 100)
    out[y0:y1, x0:x1] = lab2bgr(lab_s)


def m3(orig, out, it, P):
    x0, y0, x1, y1 = it['bbox']; m = it['mask']
    lab_s = bgr2lab(out[y0:y1, x0:x1]); Ls = lab_s[..., 0]
    inside = _c(it, 'inside', lambda: _inside(m.shape, it['quad'], x0, y0))
    c_s, sm, bg = _contrast(Ls, m, inside)
    if sm is None:
        return
    cs = np.median(lab_s[sm], 0); cb = np.median(lab_s[bg], 0)
    d = cs[0] - cb[0]
    sgn = np.sign(d) if abs(d) > 3.0 else (-1.0 if it['dark'] else 1.0)
    target = cs[0]
    if abs(d) < P['cmin']:
        target = cb[0] + sgn * P['cmin']
        if not (2 <= target <= 98):        # no room on that side: use the other polarity
            alt = cb[0] - sgn * P['cmin']
            target = alt if 2 <= alt <= 98 else float(np.clip(target, 2, 98))
    hf = Ls - cv2.GaussianBlur(Ls, (0, 0), 1.0)
    L_new = np.clip(target + P['tau'] * hf, 0, 100)
    w = _c(it, ('fe', P['dil'], P['fea']), lambda: feather(m, P['dil'], P['fea'])) * it['alpha']
    new = lab_s.copy(); new[..., 0] = L_new
    if P['chroma'] == 'median':
        new[..., 1] = cs[1]; new[..., 2] = cs[2]
    lab_s = (1 - w[..., None]) * lab_s + w[..., None] * new
    out[y0:y1, x0:x1] = lab2bgr(lab_s)


def _box(x, r):
    return cv2.boxFilter(x, -1, (2 * r + 1, 2 * r + 1), normalize=True, borderType=cv2.BORDER_REFLECT)


def guided(I, p, r, eps):
    mI, mp = _box(I, r), _box(p, r)
    cov = _box(I * p, r) - mI * mp; var = _box(I * I, r) - mI * mI
    a = cov / (var + eps); b = mp - a * mI
    return _box(a, r) * I + _box(b, r)


def m4(orig, out, it, P):
    x0, y0, x1, y1 = it['bbox']
    I = _c(it, 'gray', lambda: cv2.cvtColor(orig[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.)
    p = out[y0:y1, x0:x1].astype(np.float32) / 255.
    q = np.stack([guided(I, p[..., c], int(P['r']), P['eps']) for c in range(3)], -1)
    g = max(1, int(round(P['grow'] * it['h'])))
    w = _c(it, ('m4w', g), lambda: cv2.GaussianBlur(_inside(I.shape, it['quad'], x0, y0, grow=g).astype(np.float32),
                                                    (0, 0), max(1.0, g / 2))) * it['alpha']
    res = (1 - w[..., None]) * p + w[..., None] * q
    out[y0:y1, x0:x1] = np.clip(res * 255 + 0.5, 0, 255).astype(np.uint8)


FN = {'M2': m2, 'M3': m3, 'M4': m4}


def repair(method, orig, styl, insts, P=None):
    if method == 'M0':
        return styl
    P = dict(DEFAULTS[method], **(P or {}))
    out = styl.copy()
    for it in insts:
        if it['alpha'] <= 1e-3:
            continue
        if method in ('M2', 'M3') and not it['valid']:
            continue
        FN[method](orig, out, it, P)
    return out


# ---------------- readability gate ----------------
GATE_DEFAULT = {'enter': 0.80, 'exit': 0.95, 'floor': 0.4, 'beta': 0.6}


class Gate:
    """Per-instance soft gate with hysteresis and temporal EMA.

    r = readability of the stylised crop = 1 - NED(rec(stylised), reference).
    state ON when r < enter, back to OFF only when r > exit (hysteresis).
    target alpha (ON) = floor + (1-floor) * clip((exit - r)/(exit - 0), 0, 1)   (soft), OFF -> 0.
    alpha_t = beta * alpha_{t-1} + (1-beta) * target.
    """
    def __init__(self, P=None):
        self.P = dict(GATE_DEFAULT, **(P or {})); self.on = {}; self.a = {}

    def __call__(self, tid, r):
        P = self.P
        on = self.on.get(tid, False)
        if on and r > P['exit']:
            on = False
        elif not on and r < P['enter']:
            on = True
        self.on[tid] = on
        tgt = (P['floor'] + (1 - P['floor']) * float(np.clip((P['exit'] - r) / max(P['exit'], 1e-6), 0, 1))) if on else 0.0
        a = P['beta'] * self.a[tid] + (1 - P['beta']) * tgt if tid in self.a else tgt
        self.a[tid] = a
        return a


# ---------------- T2: output motion-compensated EMA ----------------
T2_DEFAULT = {'amax': 0.6, 'sig_e': 8.0}


class T2:
    """out_t = a * warp(out_{t-1}) + (1-a) * cur_t,  a = amax * exp(-err/sig_e), 0 where occluded.
    err = |orig_t - warp(orig_{t-1})| (mean over channels, 0..255), flow from the ORIGINAL frames."""
    def __init__(self, P=None):
        self.P = dict(T2_DEFAULT, **(P or {})); self.prev = None

    def __call__(self, cur, a_map):
        if self.prev is None or a_map is None:
            self.prev = cur.copy(); return cur
        out = a_map[..., None] * self.prev_w + (1 - a_map[..., None]) * cur.astype(np.float32)
        out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
        self.prev = out
        return out

    def set_warped_prev(self, warp_fn):
        if self.prev is not None:
            self.prev_w = warp_fn(self.prev).astype(np.float32)


def t2_alpha(orig_t, orig_prev_w, occ, P=None):
    P = dict(T2_DEFAULT, **(P or {}))
    err = np.abs(orig_t.astype(np.float32) - orig_prev_w.astype(np.float32)).mean(-1)
    a = P['amax'] * np.exp(-err / P['sig_e'])
    a[occ] = 0.0
    return a.astype(np.float32)
