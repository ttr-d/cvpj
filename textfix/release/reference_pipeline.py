"""Reference implementation of the on-device pipeline, using ONLY the exported models in release/models and
release/params.json. Port this to Swift / Core ML / Metal and compare against release/test_vectors.

Per frame (camera frame I_t, text boxes from the app's text detector, e.g. Apple Vision):
    1. P_t  = AesFA_<style>(I_t)                                   models/aesfa_<style>_<H>x<W>.pt
    2. P'_t = M2g(I_t, P_t, text boxes)                            per box: stroke mask from I_t, L-channel repair
    3. O_t  = temporal(P'_t)    'lai': models/lai_step_<h>x<w>.pt  (low-resolution mode if h < H)
                                't2' : motion-compensated EMA with optical flow (Vision on iPhone; OpenCV DIS here)
                                'none'
The text repair runs BEFORE the temporal step.

    python release/reference_pipeline.py --make-test-vectors          # writes release/test_vectors/
    python release/reference_pipeline.py --check                      # re-runs and compares with the stored vectors
"""
import os, sys, json, argparse
import numpy as np, cv2, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from strokes import stroke_mask          # noqa: E402  (port: Otsu / adaptive threshold on L inside the quad)
from common import quad_hw               # noqa: E402
import methods                           # noqa: E402  (port: methods.m2, methods.Gate)


def to_t(bgr):                 # uint8 BGR (H,W,3) -> float RGB (1,3,H,W) in [0,1]
    return torch.from_numpy(np.ascontiguousarray(bgr[..., ::-1])).permute(2, 0, 1)[None].float() / 255.


def to_bgr(t):
    return (t[0].clamp(0, 1).permute(1, 2, 0).numpy()[..., ::-1] * 255 + 0.5).astype(np.uint8)


class PhonePipeline:
    def __init__(self, style, size=(720, 1280), temporal='lai', lai_size=(360, 640), models=os.path.join(HERE, 'models'),
                 params=os.path.join(HERE, 'params.json')):
        self.P = json.load(open(params, encoding='utf-8'))
        self.H, self.W = size; self.temporal = temporal; self.style = style
        self.aesfa = torch.jit.load(os.path.join(models, 'aesfa_%s_%dx%d.pt' % (style, self.H, self.W))).eval()
        self.m2 = self.P['m2g_text_repair']['per_style'].get(style, self.P['m2g_text_repair']['generic'])
        self.gate_p = self.P['m2g_text_repair']['gate_per_style'].get(style, {'enter': 0.9, 'exit': 1.0, 'floor': 0.4, 'beta': 0.6})
        self.gate = methods.Gate(self.gate_p)
        if temporal == 'lai':
            self.lh, self.lw = lai_size
            self.lai = torch.jit.load(os.path.join(models, 'lai_step_%dx%d.pt' % (self.lh, self.lw))).eval()
        self.t2 = self.P['temporal_alternatives']['t2']
        self.reset()

    def reset(self):
        """call at the start of a video and after a scene cut."""
        self.o_low = self.i_low = self.h = self.c = None
        self.prev_out = self.prev_orig = None
        self.gate = methods.Gate(self.gate_p)

    # ---------- 1. AesFA ----------
    @torch.no_grad()
    def stylise(self, I):
        return to_bgr(self.aesfa(to_t(I)))

    # ---------- 2. M2g ----------
    def repair(self, I, P, boxes):
        """boxes: [{'id': track id, 'quad': 4x2 corners in frame pixels, 'r': readability 0..1 or None}].
        r = 1 - NED(OCR(stylised crop), OCR(original crop)); None = ungated (alpha 1)."""
        L = cv2.cvtColor(I.astype(np.float32) / 255., cv2.COLOR_BGR2Lab)[..., 0]
        out = P.copy(); alphas = {}
        for b in boxes:
            q = np.asarray(b['quad'], np.float32)
            m, info = stroke_mask(L, q, return_info=True)
            a = 1.0 if b.get('r') is None else self.gate(b['id'], float(b['r']))
            alphas[b['id']] = a
            if a <= 1e-3 or not info['valid']:
                continue
            it = {'bbox': info['bbox'], 'mask': m, 'dark': info['dark'], 'valid': info['valid'], 'quad': q,
                  'h': quad_hw(q)[0], 'alpha': a, '_c': {}}
            methods.m2(I, out, it, dict(methods.DEFAULTS['M2'], **self.m2))
        return out, alphas

    # ---------- 3a. Lai (full or low resolution) ----------
    @torch.no_grad()
    def lai_step(self, I, P):
        Pt = to_t(P)
        low = lambda t: t if (self.lh, self.lw) == (self.H, self.W) else F.interpolate(t, size=(self.lh, self.lw), mode='area')
        p_low, i_low = low(Pt), low(to_t(I))
        if self.o_low is None:                       # first frame: pass through, state = 0
            o_low = p_low
            self.h = torch.zeros(1, 128, self.lh // 4, self.lw // 4); self.c = torch.zeros_like(self.h)
        else:
            o_low, self.h, self.c = self.lai(p_low, self.o_low, i_low, self.i_low, self.h, self.c)
        self.o_low, self.i_low = o_low, i_low       # keep the LOW-res output for the next frame
        if (self.lh, self.lw) == (self.H, self.W):
            return to_bgr(o_low)
        return to_bgr(Pt + F.interpolate(o_low - p_low, size=(self.H, self.W), mode='bilinear', align_corners=False))

    # ---------- 3b. T2 (needs optical flow; research code used RAFT, the phone would use Vision) ----------
    def t2_step(self, I, P):
        if self.prev_out is None:
            self.prev_out, self.prev_orig = P, I; return P
        g = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        bw = dis.calc(g(I), g(self.prev_orig), None)          # flow t -> t-1
        fw = dis.calc(g(self.prev_orig), g(I), None)          # flow t-1 -> t
        yy, xx = np.mgrid[0:self.H, 0:self.W].astype(np.float32)
        warp = lambda im, f: cv2.remap(im, xx + f[..., 0], yy + f[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        occ = np.linalg.norm(bw + warp(fw, bw), axis=-1) > 0.01 * (np.linalg.norm(bw, axis=-1) ** 2 + np.linalg.norm(warp(fw, bw), axis=-1) ** 2) + 0.5
        err = np.abs(I.astype(np.float32) - warp(self.prev_orig, bw).astype(np.float32)).mean(-1)
        a = self.t2['amax'] * np.exp(-err / self.t2['sig_e']); a[occ] = 0
        out = a[..., None] * warp(self.prev_out, bw).astype(np.float32) + (1 - a[..., None]) * P.astype(np.float32)
        out = np.clip(out + 0.5, 0, 255).astype(np.uint8)
        self.prev_out, self.prev_orig = out, I
        return out

    def __call__(self, frame, boxes):
        I = frame if frame.shape[:2] == (self.H, self.W) else cv2.resize(frame, (self.W, self.H), interpolation=cv2.INTER_AREA)
        P = self.stylise(I)
        R, alphas = self.repair(I, P, boxes)
        O = self.lai_step(I, R) if self.temporal == 'lai' else self.t2_step(I, R) if self.temporal == 't2' else R
        return {'input': I, 'aesfa': P, 'm2g': R, 'final': O, 'alpha': alphas}


# ---------------- synthetic test clip (no dataset images: drawn here) ----------------
def synthetic_clip(n=4, H=720, W=1280, seed=0):
    rng = np.random.default_rng(seed)
    big = np.zeros((H + 200, W + 400, 3), np.uint8)
    noise = cv2.resize(rng.integers(0, 255, (24, 40, 3), dtype=np.uint8), (W + 400, H + 200), interpolation=cv2.INTER_CUBIC)
    big[:] = noise // 2 + 60
    for k in range(9):                                        # "buildings"
        x0 = int(rng.integers(0, W + 300)); w = int(rng.integers(80, 260)); y0 = int(rng.integers(40, 300))
        cv2.rectangle(big, (x0, y0), (x0 + w, H + 200), tuple(int(c) for c in rng.integers(40, 200, 3)), -1)
    signs = [((260, 230), 'CAFE OPEN 24H', (30, 30, 160), (255, 255, 255), 2.2),
             ((820, 420), 'BOOKS & MAPS', (225, 225, 225), (20, 20, 20), 1.6),
             ((380, 600), 'Bus 51  Main St', (40, 120, 40), (240, 240, 240), 1.1)]
    quads = []
    for (x, y), txt, bg, fg, sc in signs:
        (tw, th), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_DUPLEX, sc, 2)
        cv2.rectangle(big, (x - 14, y - th - 14), (x + tw + 14, y + base + 12), bg, -1)
        cv2.putText(big, txt, (x, y), cv2.FONT_HERSHEY_DUPLEX, sc, fg, 2, cv2.LINE_AA)
        quads.append(np.array([[x - 4, y - th - 6], [x + tw + 4, y - th - 6], [x + tw + 4, y + base + 4], [x - 4, y + base + 4]], np.float32))
    frames, boxes = [], []
    for t in range(n):                                        # slow pan + slight zoom-free drift
        dx, dy = 100 + 6 * t, 60 + 2 * t
        frames.append(big[dy:dy + H, dx:dx + W].copy())
        boxes.append([{'id': i, 'quad': (q - [dx, dy]).tolist(), 'r': 0.5} for i, q in enumerate(quads)])
    return frames, boxes


def run_clip(style, temporal, lai_size):
    pipe = PhonePipeline(style, temporal=temporal, lai_size=lai_size)
    frames, boxes = synthetic_clip()
    return [pipe(f, b) for f, b in zip(frames, boxes)], boxes


def main(a):
    """test_vectors/common/{input,aesfa,m2g}_<t>.png are shared by all cases (same style, boxes and frames);
    test_vectors/<case>/final_<t>.png is the output after the temporal step. Compare with a tolerance of a few
    levels (Core ML runs in fp16; the T2 case also depends on the optical flow used)."""
    d = os.path.join(HERE, 'test_vectors')
    cases = [('great_wave', 'lai', (360, 640)), ('great_wave', 'lai', (720, 1280)), ('great_wave', 't2', None)]
    worst = 0

    def io(path, im):
        nonlocal worst
        if a.make_test_vectors:
            os.makedirs(os.path.dirname(path), exist_ok=True); cv2.imwrite(path, im, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        else:
            diff = int(np.abs(cv2.imread(path).astype(int) - im.astype(int)).max()); worst = max(worst, diff)
            print('  %-48s max |diff| %d' % (os.path.relpath(path, d), diff))
    for n, (style, temporal, ls) in enumerate(cases):
        name = '%s_%s%s' % (style, temporal, '' if ls is None else '_%dx%d' % ls)
        outs, boxes = run_clip(style, temporal, ls or (720, 1280))
        if a.make_test_vectors and n == 0:
            json.dump({'style': style, 'size': [720, 1280], 'boxes': boxes,
                       'cases': {'%s_%s%s' % (s_, t_, '' if l_ is None else '_%dx%d' % l_): {'temporal': t_, 'lai_size': l_} for s_, t_, l_ in cases},
                       'note': 'boxes[t] = text boxes of frame t; r = readability fed to the gate. PNGs are 8-bit, '
                               'normal colour order. Compare with a tolerance of a few levels (fp16).'},
                      open(os.path.join(d, 'cases.json') if os.path.isdir(d) else (os.makedirs(d) or os.path.join(d, 'cases.json')), 'w'), indent=1)
        for t, o in enumerate(outs):
            if n == 0:
                for k in ('input', 'aesfa', 'm2g'):
                    io(os.path.join(d, 'common', '%s_%d.png' % (k, t)), o[k])
            io(os.path.join(d, name, 'final_%d.png' % t), o['final'])
    print('written to ' + d if a.make_test_vectors else 'worst max |diff| = %d' % worst)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--make-test-vectors', action='store_true'); ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    main(a)
