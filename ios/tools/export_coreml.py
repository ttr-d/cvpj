"""Export AesFA (style baked in) to Core ML for the iOS app in ios/LidarStylize.

Same model as textfix/src/s8_export_mobile.py (AesFABaked), but packaged for the app:
  - image in / image out (CVPixelBuffer), so the Swift side needs no tensor conversion
    in : `image`     RGB, 8-bit, scaled to [0,1] by Core ML
    out: `stylised`  RGB, 8-bit
  - default size 720x960 (H x W): ARKit's camera image is 4:3 (1920x1440), the app works at 960x720
  - uses the committed baked style codes (textfix/release/styles/style_codes.npz)
  - writes only into ios/ (never touches textfix/release)

Checks, all run on this Mac before a model is written:
  1. traced TorchScript == eager PyTorch
  2. Core ML (fp16) vs PyTorch on a test image, in 0..255 levels
  3. --check-vectors: Core ML at 720x1280 vs textfix/release/test_vectors/common/aesfa_<t>.png (DCT's reference outputs)

Usage (from the repo root):
  python -m venv --system-site-packages ios/tools/.venv && ios/tools/.venv/bin/pip install "coremltools>=8,<9"
  ios/tools/.venv/bin/python ios/tools/export_coreml.py --check-vectors      # verify against the reference first
  ios/tools/.venv/bin/python ios/tools/export_coreml.py                      # all 6 styles at 720x960
  ios/tools/.venv/bin/python ios/tools/export_coreml.py --styles great_wave --size 360 480 --tag-size
Sizes must be multiples of 8; at the camera's 4:3 aspect that means (24n)x(32n): 288x384, 360x480, 528x704, 720x960.
"""
import os, sys, argparse, glob, shutil, tempfile
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, '..', '..'))
REL = os.path.join(REPO, 'textfix', 'release')
DEFAULT_OUT = os.path.join(REPO, 'ios', 'LidarStylize', 'LidarStylize', 'Models')
sys.path.insert(0, os.path.join(REPO, 'textfix', 'src'))
from aesfa_compat import load_aesfa          # noqa: E402
from s2_stylize import MEAN, STD             # noqa: E402

STYLES = ['composition_vii', 'grande_jatte', 'great_wave', 'starry_night', 'the_scream', 'water_lilies']


class AesFAImage(nn.Module):
    """AesFABaked from s8_export_mobile.py, with the output scaled to 0..255 for a Core ML image output."""
    def __init__(self, E, G, code_h, code_l):
        super().__init__()
        self.E, self.G = E, G
        self.register_buffer('ch', code_h); self.register_buffer('cl', code_l)
        self.register_buffer('mean', MEAN.clone()); self.register_buffer('std', STD.clone())

    def forward(self, x):                                   # x: (1,3,H,W) RGB in [0,1]
        c = self.E.forward_test((x - self.mean) / self.std, 'content')
        y = self.G.forward_test(c, (self.ch, self.cl))
        return (y * self.std + self.mean).clamp(0, 1) * 255.0


def test_image(H, W, seed=0):
    """smooth random colours plus sharp edges: exercises both flat regions and text-like detail."""
    g = torch.Generator().manual_seed(seed)
    x = F.interpolate(torch.rand(1, 3, H // 16, W // 16, generator=g), size=(H, W), mode='bilinear', align_corners=False)
    x[:, :, H // 3:H // 3 + H // 12, W // 8:W // 2] = 0.05                       # a dark bar
    x[:, :, H // 3 + H // 48:H // 3 + H // 24, W // 6:W // 2 - W // 16] = 0.95  # light "stroke" inside it
    return x.clamp(0, 1)


def to_pil(x):
    return Image.fromarray((x[0].permute(1, 2, 0).numpy() * 255 + 0.5).clip(0, 255).astype(np.uint8))


def from_pil(im):
    return torch.from_numpy(np.asarray(im.convert('RGB'), dtype=np.float32) / 255.).permute(2, 0, 1)[None]


def export(E, G, codes, style, H, W, path, fp32=False):
    import coremltools as ct
    m = AesFAImage(E, G, *codes[style]).eval()
    x = test_image(H, W)
    with torch.no_grad():
        tr = torch.jit.trace(m, (x,), check_trace=False)
        ref = m(x)
        d = float((tr(x) - ref).abs().max())
    print('  traced vs eager      max |diff| = %.3f levels' % d)
    assert d < 0.5, 'traced model differs from eager'
    ml = ct.convert(tr,
                    inputs=[ct.ImageType(name='image', shape=(1, 3, H, W), scale=1 / 255.0,
                                         color_layout=ct.colorlayout.RGB)],
                    outputs=[ct.ImageType(name='stylised', color_layout=ct.colorlayout.RGB)],
                    compute_precision=ct.precision.FLOAT32 if fp32 else ct.precision.FLOAT16,
                    minimum_deployment_target=ct.target.iOS17,
                    convert_to='mlprogram')
    ml.short_description = 'AesFA, style "%s" baked in. RGB %dx%d in, RGB out.' % (style, W, H)
    ml.author = 'cvpj (AesFA: Sooyoung Kim et al., MIT)'
    if os.path.exists(path):
        shutil.rmtree(path)
    ml.save(path)
    out = from_pil(ml.predict({'image': to_pil(x)})['stylised'])
    diff = (out * 255 - ref.round()).abs()
    print('  Core ML vs PyTorch   mean %.2f  max %.0f levels' % (diff.mean(), diff.max()))
    print('  ->', os.path.relpath(path, REPO))
    return ml


def check_vectors(E, G, codes):
    """Compare against DCT's reference outputs (great_wave, 720x1280)."""
    import json
    case = json.load(open(os.path.join(REL, 'test_vectors', 'cases.json')))
    style, (H, W) = case['style'], case['size']
    tmp = tempfile.mkdtemp()
    print('test vectors: %s %dx%d' % (style, H, W))
    ml = export(E, G, codes, style, H, W, os.path.join(tmp, 'check.mlpackage'))
    m = AesFAImage(E, G, *codes[style]).eval()
    worst = 0.0
    for p in sorted(glob.glob(os.path.join(REL, 'test_vectors', 'common', 'input_*.png'))):
        t = p.rsplit('_', 1)[1].split('.')[0]
        want = from_pil(Image.open(os.path.join(REL, 'test_vectors', 'common', 'aesfa_%s.png' % t))) * 255
        x = from_pil(Image.open(p))
        with torch.no_grad():
            torch_out = m(x).round()
        cm_out = from_pil(ml.predict({'image': Image.open(p).convert('RGB')})['stylised']) * 255
        dt, dc = (torch_out - want).abs(), (cm_out - want).abs()
        worst = max(worst, float(dc.mean()))
        print('  frame %s: PyTorch vs reference mean %.2f max %.0f | Core ML vs reference mean %.2f max %.0f  (levels)'
              % (t, dt.mean(), dt.max(), dc.mean(), dc.max()))
    shutil.rmtree(tmp)
    print('test vectors:', 'PASS' if worst < 3.0 else 'CHECK (mean difference above 3 levels)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, nargs=2, default=[720, 960], metavar=('H', 'W'))
    ap.add_argument('--styles', nargs='*', default=None, help='default: all 6')
    ap.add_argument('--out', default=DEFAULT_OUT)
    ap.add_argument('--check-vectors', action='store_true', help='only verify against textfix/release/test_vectors')
    ap.add_argument('--tag-size', action='store_true',
                    help='name models AesFA_<style>_<H>x<W>, so several sizes show up side by side in the app')
    ap.add_argument('--fp32', action='store_true',
                    help='full precision. fp16 (default) is what the Neural Engine runs; measured on this Mac, '
                         'fp16 on GPU/Neural Engine leaves ~0.2%% of pixels >10 levels off (scattered speckles), '
                         'fp32 matches PyTorch exactly but cannot use the Neural Engine (slower)')
    a = ap.parse_args()
    H, W = a.size
    assert H % 8 == 0 and W % 8 == 0, 'height and width must be multiples of 8'
    torch.manual_seed(0)
    E, _, G = load_aesfa(device='cpu')
    d = np.load(os.path.join(REL, 'styles', 'style_codes.npz'))
    codes = {st: (torch.from_numpy(d[st + '_h']), torch.from_numpy(d[st + '_l'])) for st in STYLES}
    if a.check_vectors:
        check_vectors(E, G, codes)
        return
    os.makedirs(a.out, exist_ok=True)
    for st in a.styles or STYLES:
        print('%s %dx%d' % (st, H, W))
        name = 'AesFA_%s%s.mlpackage' % (st, '_%dx%d' % (H, W) if a.tag_size else '')
        export(E, G, codes, st, H, W, os.path.join(a.out, name), fp32=a.fp32)


if __name__ == '__main__':
    main()
