"""Export the Lai temporal network (textfix/release/models/transformnet.pth) to Core ML for ios/LidarStylize.

The release spec's "low-resolution mode" (textfix/release/params.json -> lai.low_resolution_mode) is built into the
model, so the app only passes buffers around:

    inputs   p        RGB image, H×W      this frame after AesFA + M2g (P'_t), full working resolution
             i        RGB image, H/2×W/2  this camera frame, already halved (area average)
             o_prev   tensor 1×3×H/2×W/2  previous low-res output (o_low of the last frame)
             i_prev   tensor 1×3×H/2×W/2  previous low-res camera frame (i_low of the last frame)
             h, c     tensor 1×128×H/8×W/8  ConvLSTM state
    outputs  out      RGB image, H×W      O_t = P'_t + bilinear-upsample(o_low − p_low)
             o_low, i_low, h_out, c_out   -> next frame's o_prev, i_prev, h, c
             p_low                        -> first frame: o_prev = p_low (the spec: pass through, state = 0)

Checks (on this Mac, before writing):
  1. traced == eager PyTorch
  2. Core ML vs PyTorch over 6 frames fed back into each other (state included), in 0..255 levels
  3. --check-vectors: the same wrapper at 720×1280 vs textfix/release/test_vectors/great_wave_lai_360x640/final_<t>.png

Usage (from the repo root):
  ios/tools/.venv/bin/python ios/tools/export_lai.py --check-vectors
  ios/tools/.venv/bin/python ios/tools/export_lai.py                  # 720×960 -> Lai at 360×480
"""
import os, sys, argparse, glob, json, shutil, tempfile
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
REL = os.path.join(REPO, 'textfix', 'release')
DEFAULT_OUT = os.path.join(REPO, 'ios', 'LidarStylize', 'LidarStylize', 'Models')
sys.path.insert(0, os.path.join(REPO, 'textfix', 'src'))
from lai import TransformNet          # noqa: E402


class LaiPhone(nn.Module):
    """One Lai step in low-resolution mode (half the input size), as in reference_pipeline.lai_step."""
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, p, i, o_prev, i_prev, h, c):             # p, i in [0, 1]
        p_low = F.avg_pool2d(p, 2)                             # = F.interpolate(mode='area') for a factor of 2
        o, (h, c) = self.net(p_low, o_prev, i, i_prev, (h, c))
        o = o.clamp(0, 1)
        out = (p + F.interpolate(o - p_low, scale_factor=2, mode='bilinear', align_corners=False)).clamp(0, 1)
        return out * 255.0, o, i * 1.0, h, c, p_low


def load_net():
    sd = torch.load(os.path.join(REL, 'models', 'transformnet.pth'), map_location='cpu', weights_only=True)
    net = TransformNet()
    net.load_state_dict(sd['model'] if 'model' in sd else sd)
    return net.eval()


def inputs(H, W):
    """two smooth, slightly shifted frames: exercises the recurrence like a slow pan."""
    g = torch.Generator().manual_seed(0)
    base = F.interpolate(torch.rand(1, 3, H // 8 + 2, W // 8 + 2, generator=g), size=(H + 16, W + 16), mode='bilinear')
    return [base[..., k:k + H, k:k + W].clamp(0, 1) for k in range(6)]


def to_pil(x):
    return Image.fromarray((x[0].permute(1, 2, 0).numpy() * 255 + 0.5).clip(0, 255).astype(np.uint8))


def from_pil(im):
    return torch.from_numpy(np.asarray(im.convert('RGB'), dtype=np.float32) / 255.).permute(2, 0, 1)[None]


def export(H, W, path, fp32=False):
    import coremltools as ct
    LH, LW = H // 2, W // 2
    assert LH % 4 == 0 and LW % 4 == 0, 'Lai needs the half size to be a multiple of 4'
    m = LaiPhone(load_net()).eval()
    z = torch.zeros(1, 128, LH // 4, LW // 4)
    frames = inputs(H, W)
    low = lambda x: F.avg_pool2d(x, 2)
    args = (frames[1], low(frames[1]), low(frames[0]), low(frames[0]), z, z)
    with torch.no_grad():
        tr = torch.jit.trace(m, args, check_trace=False)
        d = max(float((a - b).abs().max()) for a, b in zip(tr(*args), m(*args)))
    print('  traced vs eager      max |diff| = %.2e' % d)
    assert d < 1e-3
    ml = ct.convert(tr,
                    inputs=[ct.ImageType(name='p', shape=(1, 3, H, W), scale=1 / 255.0, color_layout=ct.colorlayout.RGB),
                            ct.ImageType(name='i', shape=(1, 3, LH, LW), scale=1 / 255.0, color_layout=ct.colorlayout.RGB),
                            ct.TensorType(name='o_prev', shape=(1, 3, LH, LW)),
                            ct.TensorType(name='i_prev', shape=(1, 3, LH, LW)),
                            ct.TensorType(name='h', shape=(1, 128, LH // 4, LW // 4)),
                            ct.TensorType(name='c', shape=(1, 128, LH // 4, LW // 4))],
                    outputs=[ct.ImageType(name='out', color_layout=ct.colorlayout.RGB),
                             ct.TensorType(name='o_low'), ct.TensorType(name='i_low'),
                             ct.TensorType(name='h_out'), ct.TensorType(name='c_out'), ct.TensorType(name='p_low')],
                    compute_precision=ct.precision.FLOAT32 if fp32 else ct.precision.FLOAT16,
                    minimum_deployment_target=ct.target.iOS17, convert_to='mlprogram')
    ml.short_description = 'Lai temporal step (low-resolution mode, %dx%d inside), RGB %dx%d in/out.' % (LW, LH, W, H)
    ml.author = 'cvpj (Lai et al. 2018, re-implemented and trained in textfix)'
    if os.path.exists(path):
        shutil.rmtree(path)
    ml.save(path)

    # Recurrence check: run both for 6 frames, each feeding its own state forward.
    worst = 0.0
    with torch.no_grad():
        st_t = st_c = None
        for t, f in enumerate(frames):
            p = (f + 0.03 * torch.randn(f.shape, generator=torch.Generator().manual_seed(t))).clamp(0, 1)  # "flicker"
            p8 = from_pil(to_pil(p)); i8 = from_pil(to_pil(f.clone()))           # what the phone feeds: 8-bit images
            i_low = low(i8)
            if st_t is None:                                                     # first frame: pass through
                st_t = (low(p8), i_low, z, z)
                cm = ml.predict({'p': to_pil(p8), 'i': to_pil(i_low), 'o_prev': np.zeros((1, 3, LH, LW), np.float32),
                                 'i_prev': np.zeros((1, 3, LH, LW), np.float32), 'h': z.numpy(), 'c': z.numpy()})
                st_c = (cm['p_low'], cm['i_low'], z.numpy(), z.numpy())
                continue
            out_t, o_t, il_t, h_t, c_t, _ = m(p8, i_low, *st_t)
            cm = ml.predict({'p': to_pil(p8), 'i': to_pil(i_low), 'o_prev': st_c[0], 'i_prev': st_c[1], 'h': st_c[2], 'c': st_c[3]})
            st_t = (o_t, il_t, h_t, c_t)
            st_c = (cm['o_low'], cm['i_low'], cm['h_out'], cm['c_out'])
            diff = (from_pil(cm['out']) * 255 - out_t.round()).abs()
            worst = max(worst, float(diff.mean()))
            print('  frame %d  Core ML vs PyTorch   mean %.2f  max %.0f levels' % (t, diff.mean(), diff.max()))
    print('  ->', os.path.relpath(path, REPO))
    return ml, worst


def check_vectors():
    """The same wrapper at 720×1280 (Lai at 360×640) on DCT's test frames vs great_wave_lai_360x640/final_<t>.png."""
    case = json.load(open(os.path.join(REL, 'test_vectors', 'cases.json')))
    H, W = case['size']
    tmp = tempfile.mkdtemp()
    ml, _ = export(H, W, os.path.join(tmp, 'check.mlpackage'))
    z = np.zeros((1, 128, H // 8, W // 8), np.float32)
    worst = 0.0
    st = None
    for p in sorted(glob.glob(os.path.join(REL, 'test_vectors', 'common', 'm2g_*.png'))):
        t = p.rsplit('_', 1)[1].split('.')[0]
        P = Image.open(p).convert('RGB')
        I = from_pil(Image.open(os.path.join(REL, 'test_vectors', 'common', 'input_%s.png' % t)))
        i_low = to_pil(F.interpolate(I, size=(H // 2, W // 2), mode='area'))
        want = from_pil(Image.open(os.path.join(REL, 'test_vectors', 'great_wave_lai_360x640', 'final_%s.png' % t))) * 255
        feed = {'p': P, 'i': i_low, 'o_prev': np.zeros((1, 3, H // 2, W // 2), np.float32),
                'i_prev': np.zeros((1, 3, H // 2, W // 2), np.float32), 'h': z, 'c': z}
        if st is not None:
            feed.update(o_prev=st[0], i_prev=st[1], h=st[2], c=st[3])
        cm = ml.predict(feed)
        if st is None:
            st = (cm['p_low'], cm['i_low'], z, z)
            got = from_pil(P) * 255                                           # first frame: output = M2g frame
        else:
            st = (cm['o_low'], cm['i_low'], cm['h_out'], cm['c_out'])
            got = from_pil(cm['out']) * 255
        d = (got - want).abs()
        worst = max(worst, float(d.mean()))
        print('  frame %s: Core ML vs reference final  mean %.2f  max %.0f levels' % (t, d.mean(), d.max()))
    shutil.rmtree(tmp)
    print('test vectors:', 'PASS' if worst < 3.0 else 'CHECK (mean difference above 3 levels)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, nargs=2, default=[720, 960], metavar=('H', 'W'),
                    help='size of P (the app\'s working resolution); Lai runs at half of it')
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--check-vectors', action='store_true')
    ap.add_argument('--fp32', action='store_true')
    a = ap.parse_args()
    torch.manual_seed(0)
    if a.check_vectors:
        check_vectors()
        return
    H, W = a.size
    os.makedirs(a.out, exist_ok=True)
    print('Lai %dx%d (inside: %dx%d)' % (H, W, H // 2, W // 2))
    export(H, W, os.path.join(a.out, 'Lai_%dx%d.mlpackage' % (H, W)), fp32=a.fp32)


if __name__ == '__main__':
    main()
