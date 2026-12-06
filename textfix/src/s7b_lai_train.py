"""Train the blind temporal-consistency TransformNet (Lai et al. 2018) on AesFA outputs.

Loss (as in the paper / official train.py, L1 criterion):
    100 * short-term   sum_t | M_t * (O_t - warp(O_{t-1})) |
  + 100 * long-term    sum_{t>=2} | M_t0 * (O_t - warp(O_0)) |
  +  10 * perceptual   sum_t | VGG(O_t) - VGG(P_t) |          (relu4_1 of AdaIN's vgg_normalised, local file)
  M = exp(-50 * ||I_t - warp(I_s)||^2) non-occlusion weight, warps use the flow between ORIGINAL frames.
Flow: real batches -> RAFT-small (torchvision, already cached) on the crops; synthetic batches -> exact (from the
stored similarity matrices). Batches alternate real / synthetic.
Differences from the paper (documented in the report): 7 instead of 11 frames, 192 crops, no scale augmentation
(test resolution = native), ~ITERS iterations instead of 100k, RAFT-small instead of FlowNet2.

The defaults reproduce the run in the report (8 GB GPU). On a bigger GPU, e.g. 16-24 GB:
    python src/s7b_lai_train.py --out work/lai/transformnet_v2.pth --precision fp32 --seq 11 --crop 256 --bs 8 \
        --iters 60000 --vgg-w 30 --lowfreq-w 10 --flow raft_large
  --precision  bf16 (default, what the report used) | fp16 (with loss scaling) | fp32 (most exact, ~2x memory)
  --seq        frames per training sequence for the real videos (paper: 11; synthetic sequences have 7)
  --vgg-w      perceptual weight; 10 = paper, but with AesFA's vgg_normalised it was too weak (colours faded)
  --lowfreq-w  extra L1 between 8x average-pooled O_t and P_t: keeps colours / large-scale style (0 = off)
  --flow       raft_small (default) | raft_large (more exact flow for the loss masks, slower)
"""
import contextlib
import torch.utils.checkpoint as cp
import os, sys, time, random, argparse
import numpy as np, cv2, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
sys.path.insert(0, os.path.dirname(__file__))
from common import *
from lai import TransformNet, warp, vgg_relu41, CKPT

LAI = os.path.join(WORK, 'lai')
SEQ, CROP = 7, 192          # defaults; overwritten from the command line in main()
REAL_DIR, SYNTH_DIR = os.path.join(LAI, 'real'), os.path.join(LAI, 'synth')


def to_t(ims):           # list of BGR uint8 -> (T,3,H,W) RGB float [0,1]
    a = np.stack(ims)[..., ::-1].astype(np.float32) / 255.
    return torch.from_numpy(np.ascontiguousarray(a)).permute(0, 3, 1, 2)


class RealSeq(Dataset):
    # settings are stored on the instance: DataLoader workers on Windows are fresh processes and do not see
    # module globals changed in main()
    def __init__(self, n, root, seq, crop):
        self.root, self.seq, self.crop = root, seq, crop
        self.idx = jload(os.path.join(root, 'index.json')); self.n = n
        self.runs = {v: [r for r in self.idx[v]['runs'] if r[1] - r[0] >= seq] for v in self.idx}
        self.vids = [v for v in self.idx if self.runs[v]]

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        rng = random.Random(k * 7919 + int(time.time() * 1e3) % 100000)
        v = rng.choice(self.vids); e = self.idx[v]
        SEQ, CROP = self.seq, self.crop
        a, b = rng.choice(self.runs[v]); s = rng.randrange(a, b - SEQ + 1); st = rng.choice(e['styles'])
        d = os.path.join(self.root, v)
        o = [imread(os.path.join(d, 'orig', '%04d.png' % i)) for i in range(s, s + SEQ)]
        p = [imread(os.path.join(d, st, '%04d.png' % i)) for i in range(s, s + SEQ)]
        H, W = o[0].shape[:2]; y = rng.randrange(0, H - CROP + 1); x = rng.randrange(0, W - CROP + 1)
        o = [im[y:y + CROP, x:x + CROP] for im in o]; p = [im[y:y + CROP, x:x + CROP] for im in p]
        if rng.random() < 0.5:
            o = [im[:, ::-1] for im in o]; p = [im[:, ::-1] for im in p]
        if rng.random() < 0.5:                                    # temporal order augmentation (as in the paper)
            o, p = o[::-1], p[::-1]
        return to_t(o), to_t(p)


class SynthSeq(Dataset):
    def __init__(self, n, root, crop):
        self.root, self.crop = root, crop; self.idx = jload(os.path.join(root, 'index.json')); self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, k):
        rng = random.Random(k * 104729 + int(time.time() * 1e3) % 100000)
        e = rng.choice(self.idx); d = os.path.join(self.root, e['dir'])
        order = list(range(len(e['mats'])))
        if rng.random() < 0.5:
            order = order[::-1]
        o = [imread(os.path.join(d, 'orig_%d.png' % i)) for i in order]
        p = [imread(os.path.join(d, 'styl_%d.png' % i)) for i in order]
        M = [np.array(e['mats'][i]) for i in order]
        CROP = min(self.crop, o[0].shape[0])
        S = o[0].shape[0]; y = rng.randrange(0, S - CROP + 1); x = rng.randrange(0, S - CROP + 1)
        yy, xx = np.mgrid[0:S, 0:S].astype(np.float64)
        P = np.stack([xx.ravel(), yy.ravel(), np.ones(S * S)])

        def flow(t, s):      # backward flow at frame t pointing into frame s
            q = M[s] @ np.linalg.inv(M[t]) @ P
            return np.stack([(q[0] - P[0]).reshape(S, S), (q[1] - P[1]).reshape(S, S)])[:, y:y + CROP, x:x + CROP]
        n = len(order)
        fst = np.stack([flow(t, t - 1) for t in range(1, n)]).astype(np.float32)
        flt = np.stack([flow(t, 0) for t in range(2, n)]).astype(np.float32)
        o = [im[y:y + CROP, x:x + CROP] for im in o]; p = [im[y:y + CROP, x:x + CROP] for im in p]
        return to_t(o), to_t(p), torch.from_numpy(fst), torch.from_numpy(flt)


def raft_flows(raft, o):
    """o (B,T,3,H,W) in [0,1] -> short-term flows (B,T-1,2,H,W) t->t-1 and long-term (B,T-2,2,H,W) t->0"""
    B, T = o.shape[:2]
    a = [o[:, t] for t in range(1, T)] + [o[:, t] for t in range(2, T)]
    b = [o[:, t - 1] for t in range(1, T)] + [o[:, 0] for t in range(2, T)]
    A = torch.cat(a) * 2 - 1; Bm = torch.cat(b) * 2 - 1
    with torch.no_grad():
        f = raft(A, Bm)[-1]
    f = f.view(len(a), B, 2, *o.shape[-2:]).transpose(0, 1)
    return f[:, :T - 1], f[:, T - 1:]


def load_raft(kind, path=None):
    """RAFT for the training flows. Offline servers: pass --raft-weights FILE, or put the file torchvision would
    download into torch.hub.get_dir()/checkpoints/ (names below)."""
    from torchvision.models import optical_flow as of
    w = of.Raft_Large_Weights.C_T_SKHT_V2 if kind == 'raft_large' else of.Raft_Small_Weights.C_T_V2
    net = of.raft_large(weights=None) if kind == 'raft_large' else of.raft_small(weights=None)
    if path is None:
        fname = os.path.basename(w.url)
        path = os.path.join(torch.hub.get_dir(), 'checkpoints', fname)
        if not os.path.exists(path):
            try:
                torch.hub.load_state_dict_from_url(w.url, progress=True)
            except Exception as e:
                raise SystemExit(
                    'Cannot download the %s weights (%s).\n'
                    'Offline? Copy %s from a machine that has it (Windows: %%USERPROFILE%%/.cache/torch/hub/checkpoints) to\n'
                    '  %s\n'
                    'or pass --raft-weights /path/to/%s' % (kind, e, fname, path, fname))
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    print('RAFT weights:', path, flush=True)
    return net


def loop(it):
    while True:
        for b in it:
            yield b


def main(a):
    global SEQ, CROP, REAL_DIR
    SEQ, CROP = a.seq, a.crop
    REAL_DIR = a.real_dir or REAL_DIR
    assert os.path.exists(os.path.join(REAL_DIR, 'index.json')), 'no training data in ' + REAL_DIR + ' (run s7a_lai_data.py)'
    ckpt = a.out
    if os.path.exists(ckpt) and not a.resume and int(torch.load(ckpt, map_location='cpu', weights_only=True)['iter']) >= a.iters:
        print('already trained:', ckpt); return
    seed_all(); dev = 'cuda'
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = (a.precision != 'fp32')
    dt = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': None}[a.precision]
    amp = (lambda: torch.autocast('cuda', dtype=dt)) if dt else contextlib.nullcontext
    scaler = torch.amp.GradScaler('cuda', enabled=(a.precision == 'fp16'))
    net = TransformNet().to(dev).train()
    vgg = vgg_relu41(dev)
    raft = load_raft(a.flow, a.raft_weights).to(dev).eval()
    opt = torch.optim.Adam(net.parameters(), lr=a.lr, betas=(0.9, 0.999))
    kw = dict(batch_size=a.bs, num_workers=a.workers, persistent_workers=True, pin_memory=True)
    real = loop(DataLoader(RealSeq(10 ** 7, REAL_DIR, SEQ, CROP), **kw)); syn = loop(DataLoader(SynthSeq(10 ** 7, SYNTH_DIR, CROP), **kw))
    tag = os.path.splitext(os.path.basename(ckpt))[0]
    os.makedirs(os.path.join(ROOT, 'logs'), exist_ok=True)
    log = open(os.path.join(ROOT, 'logs', 's7b_lai_train%s.csv' % ('' if tag == 'transformnet' else '_' + tag)), 'a')
    log.write('iter,kind,st,lt,vgg,lowfreq,sec\n')
    cfg = {k: v for k, v in vars(a).items()}
    t0 = time.time(); start = 0
    if a.init and not (a.resume and os.path.exists(ckpt)):     # fine-tune: start from another model's weights
        net.load_state_dict(torch.load(a.init, map_location='cpu', weights_only=True)['model']); print('init from', a.init)
    if a.resume and os.path.exists(ckpt):
        sd = torch.load(ckpt, map_location='cpu', weights_only=True)
        net.load_state_dict(sd['model']); opt.load_state_dict(sd['opt']); start = int(sd['iter'])
        if 'scaler' in sd:
            scaler.load_state_dict(sd['scaler'])
    for it in range(start, a.iters):
        for g in opt.param_groups:          # lr halves at 50% and 75% of training
            g['lr'] = a.lr * (0.5 ** ((it >= a.iters * 0.5) + (it >= a.iters * 0.75)))
        if it % 2 == 0:
            o, p = [x.to(dev, non_blocking=True) for x in next(real)]
            fst, flt = raft_flows(raft, o); kind = 'real'
        else:
            o, p, fst, flt = [x.to(dev, non_blocking=True) for x in next(syn)]; kind = 'synth'
        T = o.shape[1]
        outs = [p[:, 0]]; state = None; st_l = lt_l = vg_l = lf_l = 0.
        with torch.no_grad(), amp():
            vp = [vgg(p[:, t]).float() for t in range(1, T)]                  # perceptual targets, no graph
        for t in range(1, T):
            o1 = outs[-1].detach()
            with amp():
                if a.grad_ckpt:     # recompute activations in backward: much less memory, ~30-40% slower
                    o2, h_, c_ = cp.checkpoint(lambda *x: (lambda r: (r[0], *r[1]))(net(*x[:4], None if x[4] is None else (x[4], x[5]))),
                                               p[:, t], o1, o[:, t], o[:, t - 1], *(state if state is not None else (None, None)),
                                               use_reentrant=False)
                    state = (h_, c_)
                    fo = cp.checkpoint(vgg, o2, use_reentrant=False)
                else:
                    o2, state = net(p[:, t], o1, o[:, t], o[:, t - 1], state)
                    fo = vgg(o2)
            o2 = o2.float()
            state = (state[0].detach().float(), state[1].detach().float())
            outs.append(o2)
            f = fst[:, t - 1]
            m = torch.exp(-50 * ((o[:, t] - warp(o[:, t - 1], f)) ** 2).sum(1, keepdim=True))
            st_l = st_l + F.l1_loss(o2 * m, warp(o1, f) * m)
            vg_l = vg_l + F.l1_loss(fo.float(), vp[t - 1])
            if a.lowfreq_w > 0:
                lf_l = lf_l + F.l1_loss(F.avg_pool2d(o2, 8), F.avg_pool2d(p[:, t], 8))
        for t in range(2, T):
            f = flt[:, t - 2]
            m = torch.exp(-50 * ((o[:, t] - warp(o[:, 0], f)) ** 2).sum(1, keepdim=True))
            lt_l = lt_l + F.l1_loss(outs[t] * m, warp(outs[0].detach(), f) * m)
        loss = a.st_w * st_l + a.lt_w * lt_l + a.vgg_w * vg_l + a.lowfreq_w * lf_l
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
        lf = float(lf_l) if a.lowfreq_w > 0 else 0.
        if it % 20 == 0:
            log.write('%d,%s,%.5f,%.5f,%.5f,%.5f,%.1f\n' % (it, kind, st_l.item(), lt_l.item(), vg_l.item(), lf, time.time() - t0)); log.flush()
        if it % 200 == 0 or it == start + 20:
            print('max mem %.2f GB batch %s' % (torch.cuda.max_memory_allocated() / 2 ** 30, tuple(o.shape)), end=' ')
            print('it %d %s st %.4f lt %.4f vgg %.4f lowfreq %.4f  %.1f min' % (it, kind, st_l.item(), lt_l.item(), vg_l.item(), lf, (time.time() - t0) / 60), flush=True)
        if (it + 1) % a.save_every == 0 or it + 1 == a.iters:
            os.makedirs(os.path.dirname(ckpt), exist_ok=True)
            torch.save({'model': net.state_dict(), 'opt': opt.state_dict(), 'scaler': scaler.state_dict(),
                        'iter': it + 1, 'config': cfg}, ckpt)
    print('done', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=20000); ap.add_argument('--bs', type=int, default=4)
    ap.add_argument('--lr', type=float, default=1e-4); ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--out', default=CKPT, help='checkpoint path (use a new name to keep the old model)')
    ap.add_argument('--precision', choices=['bf16', 'fp16', 'fp32'], default='bf16')
    ap.add_argument('--seq', type=int, default=7); ap.add_argument('--crop', type=int, default=192)
    ap.add_argument('--st-w', type=float, default=100.); ap.add_argument('--lt-w', type=float, default=100.)
    ap.add_argument('--vgg-w', type=float, default=10.); ap.add_argument('--lowfreq-w', type=float, default=0.)
    ap.add_argument('--flow', choices=['raft_small', 'raft_large'], default='raft_small')
    ap.add_argument('--save-every', type=int, default=1000)
    ap.add_argument('--raft-weights', default=None, help='local RAFT .pth (offline servers); default: torch hub cache')
    ap.add_argument('--init', default=None, help='fine-tune from these weights, e.g. work/lai/transformnet.pth')
    ap.add_argument('--grad-ckpt', action='store_true', help='gradient checkpointing: ~1/3 of the memory, slower')
    ap.add_argument('--real-dir', default=None, help='e.g. work/lai_360p/real (default work/lai/real, native resolution)')
    main(ap.parse_args())
