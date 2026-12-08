"""Stage 1c: RAFT (torchvision raft_large, C_T_SKHT_V2 weights) optical flow on the ORIGINAL clip frames.

Flow is computed at half resolution (rounded to multiples of 8) and stored as float16, in full-resolution
pixel units after rescaling.  fw[t] maps frame t -> t+1, bw[t] maps frame t+1 -> t.
"""
import os, sys
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(__file__))
from common import *


def flow_path(v):
    return os.path.join(WORK, 'flow', v + '.npz')


@torch.no_grad()
def main():
    seed_all()
    from torchvision.models.optical_flow import raft_large, Raft_Large_Weights
    w = Raft_Large_Weights.C_T_SKHT_V2
    dev = device()
    net = raft_large(weights=w).eval().to(dev)
    clips = jload(os.path.join(WORK, 'clips.json'))
    for v in videos():
        if os.path.exists(flow_path(v)):
            continue
        n = clips[v]['end'] - clips[v]['start']
        H, W = clips[v]['h'], clips[v]['w']
        h, ww = int(round(H / 2 / 8) * 8), int(round(W / 2 / 8) * 8)

        def load(i):
            t = torch.from_numpy(imread(frame_path('orig', v, i))[..., ::-1].copy()).permute(2, 0, 1)[None].float().to(dev)
            t = F.interpolate(t, size=(h, ww), mode='bilinear', align_corners=False, antialias=True)
            return t / 127.5 - 1.0
        frames = [load(i) for i in range(n)]
        fw, bw = [], []
        for i in range(n - 1):
            a, b = frames[i], frames[i + 1]
            f1 = net(a, b)[-1]; f2 = net(b, a)[-1]
            sc = torch.tensor([W / ww, H / h], device=dev).view(1, 2, 1, 1)
            fw.append((f1 * sc)[0].half().cpu().numpy()); bw.append((f2 * sc)[0].half().cpu().numpy())
        os.makedirs(os.path.dirname(flow_path(v)), exist_ok=True)
        np.savez(flow_path(v), fw=np.stack(fw), bw=np.stack(bw), H=H, W=W)
        print('flow', v, n, (h, ww), flush=True)


def load_flow(v):
    """returns fw, bw at full resolution as callables flow(t) -> (H,W,2) float32."""
    d = np.load(flow_path(v))
    H, W = int(d['H']), int(d['W'])
    fw, bw = d['fw'], d['bw']

    def up(f):
        f = f.astype(np.float32).transpose(1, 2, 0)
        return cv2.resize(f, (W, H), interpolation=cv2.INTER_LINEAR)
    return (lambda t: up(fw[t])), (lambda t: up(bw[t])), len(fw)


def warp(im, flow):
    """sample im at x + flow(x)."""
    H, W = flow.shape[:2]
    gx, gy = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    return cv2.remap(im, gx + flow[..., 0], gy + flow[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def occlusion(fw, bw):
    """forward-backward consistency (Sundaram et al. 2010). True = occluded / unreliable at frame t."""
    bw_w = warp(bw, fw)
    s = fw + bw_w
    lhs = (s ** 2).sum(-1)
    rhs = 0.01 * ((fw ** 2).sum(-1) + (bw_w ** 2).sum(-1)) + 0.5
    H, W = fw.shape[:2]
    gx, gy = np.meshgrid(np.arange(W), np.arange(H))
    out = (gx + fw[..., 0] < 0) | (gx + fw[..., 0] > W - 1) | (gy + fw[..., 1] < 0) | (gy + fw[..., 1] > H - 1)
    return (lhs > rhs) | out


if __name__ == '__main__':
    main()
