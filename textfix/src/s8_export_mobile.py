"""Export the pipeline (AesFA -> M2g text repair -> Lai temporal filter) for an iPhone app.

What is produced (all under release/):
  styles/style_codes.npz        AesFA style codes, "baked" once per style: 2 tensors (1,128,3,3) per style.
                                The phone never runs the style encoder.
  models/aesfa_<style>.pt       TorchScript AesFA content-encoder + generator with that style's code baked in
                                as a constant (the kernel predictor is folded by the converter).
                                in : image  (1,3,H,W) RGB in [0,1]      out: stylised (1,3,H,W) RGB in [0,1]
  models/lai_step.pt            TorchScript Lai TransformNet, one step, ConvLSTM state as explicit I/O.
                                in : p_t, o_prev, i_t, i_prev (1,3,H,W) RGB [0,1], h, c (1,128,H/4,W/4)
                                out: o_t (1,3,H,W) [0,1], h, c
                                First frame of a video: o_t = p_t and h = c = 0 (do not call the net).
  models/*.mlpackage            Core ML versions (only when coremltools is installed, i.e. on a Mac).
  params.json                   every parameter the phone-side code needs (normalisation, M2 per style,
                                gate, stroke mask, Lai), copied from the values used in the report.

    python src/s8_export_mobile.py                       # 720x1280 (default for real time on a phone)
    python src/s8_export_mobile.py --size 1080 1920
    python src/s8_export_mobile.py --lai-ckpt work/lai/transformnet.pth --coreml   # on a Mac with coremltools

Every traced model is checked against the eager PyTorch model on a real frame before it is written.
"""
import os, sys, json, argparse, zlib
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from aesfa_compat import load_aesfa
from s2_stylize import load_style, MEAN, STD
from lai import TransformNet, CKPT as LAI_CKPT, bgr2t
import methods, strokes, runner

REL = os.path.join(ROOT, 'release')


class AesFABaked(nn.Module):
    """RGB [0,1] -> RGB [0,1]; ImageNet normalisation inside, style code is a constant buffer."""
    def __init__(self, E, G, code_h, code_l):
        super().__init__()
        self.E, self.G = E, G
        self.register_buffer('ch', code_h); self.register_buffer('cl', code_l)
        self.register_buffer('mean', MEAN.clone()); self.register_buffer('std', STD.clone())

    def forward(self, x):
        c = self.E.forward_test((x - self.mean) / self.std, 'content')
        y = self.G.forward_test(c, (self.ch, self.cl))
        return (y * self.std + self.mean).clamp(0, 1)


class LaiStep(nn.Module):
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, p, o_prev, i, i_prev, h, c):
        o, (h, c) = self.net(p, o_prev, i, i_prev, (h, c))
        return o.clamp(0, 1), h, c


def frame(kind, H, W, st=None, t=0):
    """a real cached frame if the pipeline has been run, else a smooth random test image (fresh clone)."""
    vs = videos()
    p = (frame_path(kind, vs[2], t, st) if st else frame_path(kind, vs[2], t)) if len(vs) > 2 else ''
    if not os.path.exists(p):
        g = torch.Generator().manual_seed(zlib.crc32(('%s|%s|%d' % (kind, st, t)).encode()))
        return F.interpolate(torch.rand(1, 3, H // 16, W // 16, generator=g), size=(H, W), mode='bilinear').clamp(0, 1)
    im = imread(p)
    return bgr2t(cv2.resize(im, (W, H), interpolation=cv2.INTER_AREA), 'cpu')


def check(name, eager, traced, args):
    with torch.no_grad():
        a, b = eager(*args), traced(*args)
    a = a if isinstance(a, tuple) else (a,); b = b if isinstance(b, tuple) else (b,)
    err = max(float((x - y).abs().max()) for x, y in zip(a, b))
    print('  %-28s traced vs eager max |diff| = %.2e' % (name, err))
    assert err < 1e-3, name


def to_coreml(traced, inputs, outputs, path):
    import coremltools as ct
    m = ct.convert(traced, inputs=[ct.TensorType(name=n, shape=s) for n, s in inputs],
                   outputs=[ct.TensorType(name=n) for n in outputs],
                   compute_precision=ct.precision.FLOAT16, minimum_deployment_target=ct.target.iOS17,
                   convert_to='mlprogram')
    m.save(path); print('  ->', path)


def params_json(H, W, lai_ckpt, LH=None, LW=None):
    LH, LW = LH or H, LW or W
    best = jload(os.path.join(WORK, 'best_params.json'))
    return {
        'input': {'height': H, 'width': W, 'color': 'RGB, float in [0,1], NCHW'},
        'aesfa': {'normalisation_inside_model': True, 'mean': MEAN.flatten().tolist(), 'std': STD.flatten().tolist(),
                  'style_image_size': STYLE_SIZE, 'styles': styles()},
        'm2g_text_repair': {
            'what': 'only L (CIE Lab, 0..100) inside the feathered stroke mask of each text box: '
                    'L_new = Gauss(L_styl, sig) + k * (L_orig - Gauss(L_orig, sig)), sig = max(0.8, sig_rel * text_height); '
                    'k is negated when the stylised text polarity is reversed (contrast*sign < -3); '
                    'L_out = (1 - w) * L_styl + w * L_new, w = feather(mask, dil, fea) * gate_alpha',
            'per_style': {st: dict(methods.DEFAULTS['M2'], **runner.params_for(best, 'M2', st, True)) for st in styles()},
            'generic': dict(methods.DEFAULTS['M2'], **runner.params_for(best, 'M2', styles()[0], False)),
            'gate_per_style': {st: dict(methods.GATE_DEFAULT, **runner.gate_for(best, 'M2', st, True)) for st in styles()},
            'gate_what': 'r = 1 - NED(OCR(stylised crop), OCR(original crop)); ON if r < enter, OFF if r > exit; '
                         'target = floor + (1-floor) * clip((exit - r)/exit, 0, 1) when ON else 0; '
                         'alpha = beta * alpha_prev + (1 - beta) * target',
            'stroke_mask': {'eta_min': strokes.ETA_MIN, 'band_width_rel': 0.12,
                            'what': 'Otsu on original L inside the text quad, polarity from the border band; '
                                    'adaptive threshold when Otsu separation < eta_min (see src/strokes.py)'},
        },
        'lai': {'checkpoint': 'models/transformnet.pth', 'trained_from': os.path.relpath(lai_ckpt, ROOT).replace(os.sep, '/'), 'nf': 32, 'resblocks': 5,
                'state_channels': 128, 'state_scale': 0.25,
                'order': 'AesFA -> M2g -> Lai (the text repair must run before Lai)',
                'first_frame': 'output = input, state = zeros', 'reset_on_scene_cut': True,
                'model_input_size': [LH, LW],
                'low_resolution_mode': 'if model_input_size < input size: p_low = area-resize(P_t), i_low = area-resize(I_t); '
                                       'o_low = model(p_low, o_low_prev, i_low, i_low_prev, h, c); '
                                       'O_t = P_t + bilinear-upsample(o_low - p_low)  (fine detail / text from full-res P_t); '
                                       'keep o_low (not O_t) as o_low_prev for the next frame'},
        'temporal_alternatives': {
            'use': 'one of: lai (above), t2 (below), none; keep both in the app to compare on the device',
            't2': dict(methods.T2_DEFAULT, what='O_t = a * warp(O_{t-1}, flow_t->t-1) + (1 - a) * P_t, '
                       'a = amax * exp(-err / sig_e), err = mean_c |I_t - warp(I_{t-1})| on 0..255, a = 0 where the '
                       'forward-backward flow check marks occlusion; flow from the ORIGINAL frames '
                       '(on iPhone: Vision VNGenerateOpticalFlowRequest); known issue: ghosting on moving people'),
        },
    }


def main(a):
    H, W = a.size
    LH, LW = a.lai_size or (H, W)
    assert H % 8 == 0 and W % 8 == 0 and LH % 8 == 0 and LW % 8 == 0, 'heights and widths must be multiples of 8'
    os.makedirs(os.path.join(REL, 'models'), exist_ok=True); os.makedirs(os.path.join(REL, 'styles'), exist_ok=True)
    E, S, G = load_aesfa(device='cpu')
    # 1) bake style codes
    codes = {}
    with torch.no_grad():
        for st in styles():
            h, l = S.forward_test(load_style(st, 'cpu'), 'style'); codes[st] = (h, l)
    np.savez(os.path.join(REL, 'styles', 'style_codes.npz'),
             **{st + '_h': h.numpy() for st, (h, _) in codes.items()}, **{st + '_l': l.numpy() for st, (_, l) in codes.items()})
    print('style codes:', {st: tuple(h.shape) for st, (h, _) in codes.items()})
    # 2) AesFA per style
    x = frame('orig', H, W)
    exported = a.styles or styles()
    for st in exported:
        m = AesFABaked(E, G, *codes[st]).eval()
        with torch.no_grad():
            tr = torch.jit.trace(m, (x,), check_trace=False)
        check('aesfa_' + st, m, tr, (x,))
        p = os.path.join(REL, 'models', 'aesfa_%s_%dx%d.pt' % (st, H, W)); tr.save(p); print('  ->', p)
        if a.coreml:
            to_coreml(tr, [('image', (1, 3, H, W))], ['stylised'], p[:-3] + '.mlpackage')
    # 3) Lai step
    net = TransformNet(); sd = torch.load(a.lai_ckpt, map_location='cpu', weights_only=True)
    net.load_state_dict(sd['model'] if 'model' in sd else sd); m = LaiStep(net.eval()).eval()
    st0 = styles()[0]
    args = (frame('aesfa_T0', LH, LW, st0, 1), frame('aesfa_T0', LH, LW, st0, 0), frame('orig', LH, LW, None, 1), frame('orig', LH, LW, None, 0),
            torch.zeros(1, 128, LH // 4, LW // 4), torch.zeros(1, 128, LH // 4, LW // 4))
    with torch.no_grad():
        tr = torch.jit.trace(m, args, check_trace=False)
    check('lai_step', m, tr, args)
    p = os.path.join(REL, 'models', 'lai_step_%dx%d.pt' % (LH, LW)); tr.save(p); print('  ->', p)
    if a.coreml:
        to_coreml(tr, [('p_t', (1, 3, LH, LW)), ('o_prev', (1, 3, LH, LW)), ('i_t', (1, 3, LH, LW)), ('i_prev', (1, 3, LH, LW)),
                       ('h', (1, 128, LH // 4, LW // 4)), ('c', (1, 128, LH // 4, LW // 4))], ['o_t', 'h_out', 'c_out'],
                  p[:-3] + '.mlpackage')
    # generalisation check: traced graphs must also be right on inputs they were not traced with
    args2 = (frame('aesfa_T0', LH, LW, st0, 41), frame('aesfa_T0', LH, LW, st0, 40), frame('orig', LH, LW, None, 41), frame('orig', LH, LW, None, 40),
             torch.randn(1, 128, LH // 4, LW // 4) * 0.1, torch.randn(1, 128, LH // 4, LW // 4) * 0.1)
    check('lai_step (other frame)', m, tr, args2)
    m2 = AesFABaked(E, G, *codes[exported[0]]).eval(); tr2 = torch.jit.load(os.path.join(REL, 'models', 'aesfa_%s_%dx%d.pt' % (exported[0], H, W)))
    check('aesfa (other frame)', m2, tr2, (frame('orig', H, W, None, 60),))
    torch.save({'model': net.state_dict()}, os.path.join(REL, 'models', 'transformnet.pth'))   # weights only, no optimiser
    # 4) parameters
    jsave(params_json(H, W, a.lai_ckpt, LH, LW), os.path.join(REL, 'params.json'))
    print('done ->', REL)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, nargs=2, default=[720, 1280], metavar=('H', 'W'))
    ap.add_argument('--styles', nargs='*', default=None)
    ap.add_argument('--lai-ckpt', default=LAI_CKPT)
    ap.add_argument('--lai-size', type=int, nargs=2, default=None, metavar=('H', 'W'),
                    help='run Lai at a lower resolution than AesFA, e.g. --size 720 1280 --lai-size 360 640')
    ap.add_argument('--coreml', action='store_true', help='also write .mlpackage (needs coremltools, run on a Mac)')
    main(ap.parse_args())
