"""Stroke mask extraction on the ORIGINAL image, inside one text quad.

1. luminance L (Lab) in the quad;
2. polarity from the quad's border band (band pixels ~ background): the Otsu class whose mean is
   farther from the band median is "text";
3. Otsu threshold inside the quad; if the two classes are poorly separated (eta < ETA_MIN) a local
   adaptive threshold (block ~ 1.5 * text height) is used instead;
4. morphology (opening for text >= 20 px) and connected-component filtering
   (too small, too large, mostly lying in the border band, taller than the box).
Returns the mask in the quad's bounding box plus diagnostics.
"""
import numpy as np, cv2
from common import order_quad, quad_hw

ETA_MIN = 0.45


def _otsu(vals):
    v = np.clip(vals, 0, 100).astype(np.float32)
    hist, edges = np.histogram(v, bins=128, range=(0, 100))
    p = hist.astype(np.float64) / max(hist.sum(), 1)
    c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(p); m0 = np.cumsum(p * c); mt = m0[-1]
    w1 = 1 - w0
    sb = np.where((w0 > 0) & (w1 > 0), (mt * w0 - m0) ** 2 / np.maximum(w0 * w1, 1e-12), 0)
    k = int(np.argmax(sb))
    st = (p * (c - mt) ** 2).sum()
    return c[k], (sb[k] / st if st > 0 else 0.0)


def quad_geometry(shape, quad, margin=0.35):
    q = order_quad(quad)
    h, w = quad_hw(q)
    H, W = shape[:2]
    m = int(np.ceil(margin * h)) + 2
    x0, y0 = np.floor(q.min(0)).astype(int) - m
    x1, y1 = np.ceil(q.max(0)).astype(int) + m + 1
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    ql = q - np.array([x0, y0], np.float32)
    return (x0, y0, x1, y1), ql, h, w


def stroke_mask(L_full, quad, return_info=False):
    """L_full: float32 luminance of the whole ORIGINAL frame (0..100)."""
    (x0, y0, x1, y1), ql, h, w = quad_geometry(L_full.shape, quad)
    L = L_full[y0:y1, x0:x1]
    inside = np.zeros(L.shape, np.uint8)
    cv2.fillPoly(inside, [np.round(ql).astype(np.int32)], 1)
    bw = max(1, int(round(0.12 * h)))
    er = cv2.erode(inside, cv2.getStructuringElement(cv2.MORPH_RECT, (2 * bw + 1, 2 * bw + 1)))
    band = (inside > 0) & (er == 0)
    ins = inside > 0
    info = {'h': h, 'w': w, 'bbox': (x0, y0, x1, y1), 'valid': False}
    if ins.sum() < 20 or band.sum() < 5:
        return (np.zeros(L.shape, bool), info) if return_info else np.zeros(L.shape, bool)
    vals = L[ins]
    thr, eta = _otsu(vals)
    lo, hi = vals[vals <= thr], vals[vals > thr]
    bg = float(np.median(L[band]))
    mlo = lo.mean() if lo.size else thr; mhi = hi.mean() if hi.size else thr
    dark = abs(mlo - bg) > abs(mhi - bg)          # text is the darker class
    if eta >= ETA_MIN:
        m = (L <= thr) if dark else (L > thr)
        info['method'] = 'otsu'
    else:
        blk = int(max(3, round(1.5 * h))) | 1
        loc = cv2.blur(L, (blk, blk))
        c = 0.25 * np.std(vals)
        m = (L < loc - c) if dark else (L > loc + c)
        info['method'] = 'adaptive'
    m = m & ins
    m = m.astype(np.uint8)
    if h >= 20:
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    qa = ins.sum()
    for i in range(1, n):
        a = st[i, cv2.CC_STAT_AREA]
        if a < max(4, 0.003 * h * h):
            continue
        if a > 0.5 * qa:
            continue
        if st[i, cv2.CC_STAT_HEIGHT] > 1.3 * h + 2 and st[i, cv2.CC_STAT_WIDTH] > 1.3 * h + 2:
            continue
        comp = lab == i
        if (comp & band).sum() > 0.6 * a:
            continue
        keep[i] = True
    out = keep[lab]
    frac = out.sum() / max(qa, 1)
    info.update(dark=bool(dark), eta=float(eta), bg=bg, thr=float(thr), frac=float(frac),
                valid=bool(0.03 <= frac <= 0.6))
    if return_info:
        return out, info
    return out


def band_mask(m, r=2):
    """edge band of a stroke mask (dilate - erode)."""
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    m8 = m.astype(np.uint8)
    return (cv2.dilate(m8, k) > 0) & ~(cv2.erode(m8, k) > 0)


def feather(m, dil=1, sigma=1.0):
    """dilate by `dil` px and Gaussian-feather -> float weight 0..1."""
    m8 = m.astype(np.uint8)
    if dil > 0:
        m8 = cv2.dilate(m8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil + 1, 2 * dil + 1)))
    w = m8.astype(np.float32)
    if sigma > 0:
        w = cv2.GaussianBlur(w, (0, 0), sigma)
        w = np.maximum(w, m.astype(np.float32))
    return w
