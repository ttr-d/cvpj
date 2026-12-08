"""S0: AesFA (frozen, unchanged) + learned high-frequency skip connections (+ LoRA on the decoder convs).

Fine detail of the content image is fed into the decoder's HIGH-frequency octave stream at 1/2 and full
resolution. Colour and broad style still come from the untouched low-frequency stream. Unlike the M2 repair,
this needs no text detector at inference time: the network decides where to restore strokes.

  skip @1/2: encoder OctConv1_3 high-freq output (64 ch)  -> decoder high stream after the 1st upsample (64 ch)
  skip @1/1: encoder first 7x7 conv output        (64 ch) -> decoder high stream after the 2nd upsample (32 ch)

Each skip AdaIN-recolours the content feature with the style image's statistics at the same layer, then adds
a zero-initialised residual, so the untrained model is exactly AesFA. Trainable: 245k parameters (skips 148k,
LoRA rank 8 on 97k). Training (synthetic signs on COCO, 17 AdaIN-repo paintings, none of textfix/styles):
stroke loss (local normalised cross-correlation of luminance vs. the photo inside text masks) + 20 * L1 to
plain AesFA outside text + VGG content/style terms; ~600 Adam steps, about 2.5 min on an Apple M5 Pro.
Weights: release/models/aesfa_hfskip.pth (only the trainable tensors).
"""
import os, torch, torch.nn as nn, torch.nn.functional as F
from aesfa_compat import load_aesfa, AESFA_DIR

HFSKIP_CKPT = os.path.join(os.path.dirname(__file__), '..', 'release', 'models', 'aesfa_hfskip.pth')
# learned-skip stages: same architecture, different weights. S1's path can be overridden with HFSKIP_S1_CKPT.
STAGES = ('S0', 'S1')


def stage_ckpt(stage):
    if stage == 'S0':
        return HFSKIP_CKPT
    if stage == 'S1':
        return os.environ.get('HFSKIP_S1_CKPT') or os.path.join(os.path.dirname(HFSKIP_CKPT), 'aesfa_hfskip_real.pth')
    raise ValueError(stage)


def _stats(x):
    v = x.flatten(2)
    return v.mean(2)[..., None, None], (v.var(2) + 1e-5).sqrt()[..., None, None]


def _adain(c, s):
    cm, cs = _stats(c); sm, ss = _stats(s)
    return (c - cm) / cs * ss + sm


class LoRA(nn.Module):
    def __init__(self, conv, r):
        super().__init__(); self.conv = conv
        self.a = nn.Conv2d(conv.in_channels, r, conv.kernel_size, conv.stride, conv.padding,
                           padding_mode=conv.padding_mode, bias=False)
        self.b = nn.Conv2d(r, conv.out_channels, 1, bias=False); nn.init.zeros_(self.b.weight)
        self.in_channels, self.out_channels = conv.in_channels, conv.out_channels

    def forward(self, x):
        return self.conv(x) + self.b(self.a(x))


class Skip(nn.Module):
    def __init__(self, dec_ch, enc_ch):
        super().__init__()
        self.f = nn.Conv2d(dec_ch + enc_ch, dec_ch, 3, padding=1, padding_mode='reflect')
        self.o = nn.Conv2d(dec_ch, dec_ch, 3, padding=1, padding_mode='reflect')
        nn.init.zeros_(self.o.weight); nn.init.zeros_(self.o.bias)

    def forward(self, x, c, st):
        return x + self.o(F.relu(self.f(torch.cat([x, _adain(c, st)], 1))))


class HFSkipAesFA(nn.Module):
    """Inputs/outputs in AesFA's ImageNet-normalised space (same as netE/netG in s2_stylize)."""
    def __init__(self, ckpt=HFSKIP_CKPT, lora=8, device='cpu'):
        super().__init__()
        self.E, self.S, self.G = load_aesfa(device='cpu')          # own copy: LoRA wraps G's convs in place
        for p in self.parameters():
            p.requires_grad_(False)
        if lora:
            for name, mod in list(self.G.named_modules()):
                if 'kernelPredictor' in name:
                    continue
                for cn, ch in list(mod.named_children()):
                    if type(ch) is nn.Conv2d:
                        setattr(mod, cn, LoRA(ch, lora))
        self.skips = nn.ModuleDict({'s_half': Skip(64, 64), 's_full': Skip(32, 64)})
        if ckpt:
            sd = torch.load(ckpt, map_location='cpu', weights_only=True)
            sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}     # DDP-wrapped saves
            missing = self.load_state_dict(sd, strict=False)
            assert not missing.unexpected_keys, (ckpt, missing.unexpected_keys)
            train = [n for n, p in self.named_parameters() if p.requires_grad]       # skips + LoRA
            lost = [n for n in train if n not in sd]
            assert not lost, (ckpt, 'missing trainable tensors', lost[:5])
        self.eval().to(device)

    @staticmethod
    def _feats(enc, x):
        f0 = enc.conv(x)
        o = enc.relu(enc.OctConv1_1(f0)); o = enc.relu(enc.OctConv1_2(o)); o = enc.relu(enc.OctConv1_3(o)); f1 = o[0]
        o = enc.relu(enc.OctConv2_1(o)); o = enc.relu(enc.OctConv2_2(o)); o = enc.relu(enc.OctConv2_3(o))
        return o, f0, f1

    @torch.no_grad()
    def style(self, s):
        """style code + skip statistics, computed once per style (pooling on CPU: MPS lacks non-divisible pools)."""
        o, f0, f1 = self._feats(self.S, s)
        pool = lambda t: F.adaptive_avg_pool2d(t.cpu(), 3).to(t.device)
        return (pool(o[0]), pool(o[1])), f0, f1

    @torch.no_grad()
    def forward(self, x, style):
        sc, s0, s1 = style
        cb, c0, c1 = self._feats(self.E, x)
        G = self.G
        o = G.oct_conv_aftup_1(G.up_oct(G.OctConv1_2(G.AdaOctConv1_1(cb, sc, 'test'))))
        o = (self.skips['s_half'](o[0], c1, s1), o[1])                   # high-frequency stream only
        o = G.oct_conv_aftup_2(G.up_oct(G.OctConv2_2(G.AdaOctConv2_1(o, sc, 'test'))))
        o = (self.skips['s_full'](o[0], c0, s0), o[1])
        return G.conv4(G.OctConv3_2(G.AdaOctConv3_1(o, sc, 'test'))[0])
