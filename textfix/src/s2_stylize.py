"""Stage 1b: AesFA stylisation of the clip frames for every style, native resolution, PNG output.

T0 = original AesFA (F.instance_norm with per-frame statistics in AdaConv2d.forward).
S0 = AesFA + learned high-frequency skip connections (src/hfskip.py, weights release/models/aesfa_hfskip.pth).
S1 = the same architecture with a second checkpoint (env HFSKIP_S1_CKPT, default release/models/aesfa_hfskip_real.pth).
T1 = same weights, but the instance-norm statistics in every AdaConv2d are an exponential moving
     average across the frames of a video (momentum --t1_m; first frame uses its own statistics).
The style code (netS output) is computed once per style; it is constant over the video.
--shard i --nshards n splits the (style, mode, video) jobs round-robin, e.g. one process per GPU.
"""
import os, sys, time, argparse
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from aesfa_compat import load_aesfa, blocks
from PIL import Image

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load_style(name, dev):
    from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor
    im = Image.open(os.path.join(STYLE_DIR, name + '.jpg')).convert('RGB')
    t = Compose([Resize(STYLE_SIZE), CenterCrop(STYLE_SIZE), ToTensor()])(im)[None]
    return ((t - MEAN) / STD).to(dev)


def to_tensor(bgr, dev):
    t = torch.from_numpy(bgr[..., ::-1].copy()).permute(2, 0, 1)[None].float() / 255.
    return ((t - MEAN) / STD).to(dev)


def to_bgr(t):
    t = (t.cpu() * STD + MEAN).clamp(0, 1)[0].permute(1, 2, 0).numpy()
    return np.ascontiguousarray((t * 255 + 0.5).astype(np.uint8)[..., ::-1])


class EMANorm:
    """Replaces F.instance_norm in AdaConv2d.forward with EMA statistics (T1)."""
    def __init__(self, m):
        self.m = m; self.state = {}; self.orig = blocks.AdaConv2d.forward
        ema = self

        def fwd(mod, x, w_spatial, w_pointwise, bias):
            mu = x.mean(dim=(2, 3), keepdim=True)
            var = x.var(dim=(2, 3), keepdim=True, unbiased=False)
            k = id(mod)
            if k in ema.state:
                pm, pv = ema.state[k]
                mu = ema.m * pm + (1 - ema.m) * mu
                var = ema.m * pv + (1 - ema.m) * var
            ema.state[k] = (mu, var)
            xn = (x - mu) / torch.sqrt(var + 1e-5)
            ys = torch.cat([mod.forward_single(xn[i:i + 1], w_spatial[i], w_pointwise[i], bias[i])
                            for i in range(len(xn))], 0)
            return mod.conv(ys)
        self.fwd = fwd

    def __enter__(self):
        blocks.AdaConv2d.forward = self.fwd; return self

    def __exit__(self, *a):
        blocks.AdaConv2d.forward = self.orig

    def reset(self):
        self.state = {}


def style_code(S, s, dev):
    """netS on the CPU when the device is MPS (its 3x3 adaptive pooling of 64x64 maps is not implemented there)."""
    if dev != 'mps':
        return S.forward_test(s, 'style')
    return tuple(t.to(dev) for t in S.cpu().forward_test(s.cpu(), 'style'))


def jobs_for(styles_, vids, modes, shard=0, nshards=1):
    """(style, mode, video) jobs, round-robin split over nshards (e.g. one process per GPU)."""
    js = [(st, mode, v) for st in styles_ for mode in modes for v in vids]
    return js[shard::nshards]


def merge_timing(timing):
    """merge into WORK/aesfa_timing.json under an exclusive file lock (parallel shards)."""
    p = os.path.join(WORK, 'aesfa_timing.json')
    os.makedirs(WORK, exist_ok=True)
    try:
        import fcntl
    except ImportError:          # Windows: single process assumed
        fcntl = None
    with open(p + '.lock', 'w') as lk:
        if fcntl:
            fcntl.flock(lk, fcntl.LOCK_EX)
        old = jload(p) if os.path.exists(p) else {}
        old.update(timing)
        tmp = '%s.%d.tmp' % (p, os.getpid())
        jsave(old, tmp); os.replace(tmp, p)


@torch.no_grad()
def run(styles_, vids, modes, t1_m, dev=None, shard=0, nshards=1):
    dev = dev or device()
    jobs = jobs_for(styles_, vids, modes, shard, nshards)
    clips = jload(os.path.join(WORK, 'clips.json'))
    todo = [(st, mode, v) for st, mode, v in jobs
            if not all(os.path.exists(frame_path('aesfa_' + mode, v, i, st))
                       for i in range(clips[v]['end'] - clips[v]['start']))]
    print('shard %d/%d: %d jobs, %d to do, device %s' % (shard, nshards, len(jobs), len(todo), dev), flush=True)
    if not todo:
        return
    E, S, G = load_aesfa(device=dev)
    if dev == 'mps':
        S.cpu()
    from hfskip import HFSkipAesFA, STAGES, stage_ckpt
    hf = {m: HFSkipAesFA(ckpt=stage_ckpt(m), device=dev) for m in sorted({m for _, m, _ in todo}) if m in STAGES}
    timing, codes = {}, {}
    for st, mode, v in todo:
        if st not in codes:
            sty = load_style(st, dev)
            codes = {st: (style_code(S, sty, dev), {m: h.style(sty) for m, h in hf.items()})}
        sc, hsc = codes[st]
        n = clips[v]['end'] - clips[v]['start']
        kind = 'aesfa_' + mode
        ctx = EMANorm(t1_m) if mode == 'T1' else None
        if ctx: ctx.__enter__()
        ts = []
        try:
            for i in range(n):
                x = to_tensor(imread(frame_path('orig', v, i)), dev)
                sync(dev); t0 = time.perf_counter()
                if mode in hf:
                    y = hf[mode](x, hsc[mode])
                else:
                    y = G.forward_test(E.forward_test(x, 'content'), sc)
                sync(dev); ts.append(time.perf_counter() - t0)
                imwrite(frame_path(kind, v, i, st), to_bgr(y))
        finally:
            if ctx: ctx.__exit__()
        timing['%s/%s/%s' % (mode, st, v)] = float(np.median(ts))
        print(mode, st, v, n, 'frames, median %.1f ms' % (1e3 * np.median(ts)), flush=True)
    merge_timing(timing)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--styles', nargs='*', default=None)
    ap.add_argument('--videos', nargs='*', default=None)
    ap.add_argument('--modes', nargs='*', default=['T0', 'T1'], help='T0 T1 S0 S1')
    ap.add_argument('--t1_m', type=float, default=0.9)
    ap.add_argument('--shard', type=int, default=0, help='this process handles jobs shard, shard+nshards, ...')
    ap.add_argument('--nshards', type=int, default=1)
    a = ap.parse_args()
    assert set(a.modes) <= {'T0', 'T1', 'S0', 'S1'}, a.modes
    assert 0 <= a.shard < a.nshards, (a.shard, a.nshards)
    seed_all()
    run(a.styles or styles(), a.videos or videos(), a.modes, a.t1_m, shard=a.shard, nshards=a.nshards)
