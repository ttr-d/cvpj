"""Blind video temporal consistency network (Lai et al., ECCV 2018), re-implemented from the authors' MIT-licensed
code (github.com/phoenix104104/fast_blind_video_consistency, networks/TransformNet.py + ConvLSTM.py).

The official pretrained weights are no longer downloadable (404), so the network is trained here (s7b_lai_train.py).
Faithful details:
  * inputs  P_t (processed), O_{t-1} (previous output), I_t, I_{t-1} (original frames), all RGB in [0, 1]
  * output  O_t = P_t + tanh(net(...))   (residual)
  * nf=32, 5 residual blocks, ConvLSTM at 1/4 resolution, LeakyReLU(0.2), reflection padding
  * the original's normalisation test `self.norm in ["BN" or "IN"]` evaluates to `in ["BN"]`, so with the default
    norm='IN' no normalisation layer is ever applied (but conv bias is on). We reproduce the effective network:
    no normalisation, bias on.
Inference needs no optical flow.
"""
import os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from common import FINAL


class ConvLayer(nn.Module):
    def __init__(self, cin, cout, k, stride=1):
        super().__init__()
        self.pad = nn.ReflectionPad2d(k // 2); self.conv = nn.Conv2d(cin, cout, k, stride)

    def forward(self, x):
        return self.conv(self.pad(x))


class UpConv(nn.Module):
    def __init__(self, cin, cout, k):
        super().__init__()
        self.c = ConvLayer(cin, cout, k)

    def forward(self, x):
        return self.c(F.interpolate(x, scale_factor=2, mode='nearest'))


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c1, self.c2 = ConvLayer(c, c, 3), ConvLayer(c, c, 3)

    def forward(self, x):
        return x + self.c2(F.leaky_relu(self.c1(x), 0.2))


class ConvLSTM(nn.Module):
    def __init__(self, cin, ch, k=3):
        super().__init__()
        self.ch = ch; self.gates = nn.Conv2d(cin + ch, 4 * ch, k, padding=k // 2)

    def forward(self, x, state=None):
        if state is None:
            z = x.new_zeros(x.shape[0], self.ch, *x.shape[2:]); state = (z, z)
        h, c = state
        i, f, o, g = self.gates(torch.cat([x, h], 1)).chunk(4, 1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class TransformNet(nn.Module):
    def __init__(self, nf=32, blocks=5):
        super().__init__()
        self.conv1a, self.conv1b = ConvLayer(6, nf, 7), ConvLayer(6, nf, 7)
        self.conv2a, self.conv2b = ConvLayer(nf, 2 * nf, 3, 2), ConvLayer(nf, 2 * nf, 3, 2)
        self.conv3 = ConvLayer(4 * nf, 4 * nf, 3, 2)
        self.res = nn.ModuleList([ResBlock(4 * nf) for _ in range(blocks)])
        self.lstm = ConvLSTM(4 * nf, 4 * nf)
        self.deconv1 = UpConv(4 * nf, 2 * nf, 3); self.deconv2 = UpConv(4 * nf, nf, 3)
        self.deconv3 = ConvLayer(2 * nf, 3, 7)

    def forward(self, p2, o1, i2, i1, state=None):
        r = lambda x: F.leaky_relu(x, 0.2)
        e1a = r(self.conv1a(torch.cat([p2, o1], 1))); e1b = r(self.conv1b(torch.cat([i2, i1], 1)))
        e2a = r(self.conv2a(e1a)); e2b = r(self.conv2b(e1b))
        x = r(self.conv3(torch.cat([e2a, e2b], 1)))
        for b in self.res:
            x = b(x)
        state = self.lstm(x, state)
        d2 = r(self.deconv1(state[0]))
        d1 = r(self.deconv2(torch.cat([d2, e2a], 1)))
        y = torch.tanh(self.deconv3(torch.cat([d1, e1a], 1)))
        return p2 + y, state


# ---------------- helpers shared by training / inference ----------------
def warp(x, flow):
    """backward warp: out(p) = x(p + flow(p)); flow (B,2,H,W) in pixels."""
    B, _, H, W = x.shape
    yy, xx = torch.meshgrid(torch.arange(H, device=x.device), torch.arange(W, device=x.device), indexing='ij')
    gx = (xx[None] + flow[:, 0]) / max(W - 1, 1) * 2 - 1
    gy = (yy[None] + flow[:, 1]) / max(H - 1, 1) * 2 - 1
    return F.grid_sample(x, torch.stack([gx, gy], -1), mode='bilinear', padding_mode='border', align_corners=True)


def vgg_relu41(dev):
    """VGG19 (AdaIN 'vgg_normalised', already shipped with AesFA) up to relu4_1; input RGB [0, 1]."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('aesfa_vgg19', os.path.join(FINAL, 'AesFA', 'vgg19.py'))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    vgg = m.vgg
    vgg.load_state_dict(torch.load(os.path.join(FINAL, 'AesFA', 'vgg_normalised.pth'), map_location='cpu', weights_only=True))
    net = nn.Sequential(*list(vgg.children())[:31]).to(dev).eval()     # ... relu4_1
    for p in net.parameters():
        p.requires_grad = False
    return net


def bgr2t(im, dev):
    return torch.from_numpy(np.ascontiguousarray(im[..., ::-1])).to(dev).permute(2, 0, 1)[None].float() / 255.


def t2bgr(t):
    return (t[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()[..., ::-1] * 255 + 0.5).astype(np.uint8)


CKPT = os.environ.get('LAI_CKPT') or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'work', 'lai', 'transformnet.pth')   # LAI_CKPT: evaluate another model


class LaiFilter:
    """Stateful per-video filter: out_t = f(P_t, out_{t-1}, I_t, I_{t-1}); first frame passes through.

    scale < 1 ("low-resolution Lai"): the network runs on frames resized by `scale`; only its CORRECTION
    (o_low - p_low) is upsampled (bilinear) and added to the full-resolution P_t. Fine detail, including the
    repaired text strokes, therefore comes from the full-resolution P_t; the network can only remove flicker
    at scales coarser than ~1/scale pixels. Cost ~ scale^2.
    """
    def __init__(self, ckpt=CKPT, dev='cuda', precision='bf16', scale=1.0):
        self.dev, self.scale = dev, float(scale)
        self.dt = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': None}[precision]
        self.net = TransformNet().to(dev).eval()
        sd = torch.load(ckpt, map_location='cpu', weights_only=True)
        self.net.load_state_dict(sd['model'] if 'model' in sd else sd)
        self.prev_o = self.prev_i = self.state = None

    def _low(self, t, h, w):
        return t if (h, w) == tuple(t.shape[-2:]) else F.interpolate(t, size=(h, w), mode='area')

    @torch.no_grad()
    def __call__(self, orig_bgr, proc_bgr):
        H, W = proc_bgr.shape[:2]
        h = max(4, int(round(H * self.scale / 4)) * 4); w = max(4, int(round(W * self.scale / 4)) * 4)
        P = bgr2t(proc_bgr, self.dev)
        i2, p2 = self._low(bgr2t(orig_bgr, self.dev), h, w), self._low(P, h, w)
        if self.prev_o is None:
            o2 = p2
        else:
            with torch.autocast('cuda', dtype=self.dt, enabled=self.dt is not None):   # bf16: 1080p 4.0 GB, ~0.2 s
                o2, self.state = self.net(p2, self.prev_o, i2, self.prev_i, self.state)
            o2 = o2.float().clamp(0, 1)
        self.prev_o, self.prev_i = o2, i2
        if (h, w) == (H, W):
            return t2bgr(o2)
        corr = F.interpolate(o2 - p2, size=(H, W), mode='bilinear', align_corners=False)
        return t2bgr(P + corr)
