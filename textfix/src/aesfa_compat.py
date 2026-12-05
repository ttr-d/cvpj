"""Import the original AesFA code (unmodified) under modern PyTorch.

Compatibility changes (all done here, the AesFA repo is untouched):
  1. blocks.py does `from path import Path` (pip package "path", only used for
     checkpoint globbing in training). We register a stand-in module mapping to
     pathlib.Path, so no extra dependency is needed.
  2. torch>=2.6 defaults torch.load(weights_only=True). main.pth only contains
     state_dicts, so we load with weights_only=True explicitly and map_location.
"""
import os, sys, types, pathlib
import torch

AESFA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'AesFA'))
if AESFA_DIR not in sys.path:
    sys.path.insert(0, AESFA_DIR)
try:
    import path  # noqa
except ImportError:
    sys.modules['path'] = types.SimpleNamespace(Path=pathlib.Path)

import networks  # noqa: E402
from Config import Config  # noqa: E402
import blocks  # noqa: E402


def load_aesfa(ckpt=os.path.join(AESFA_DIR, 'ckpt', 'main.pth'), device='cpu'):
    cfg = Config()
    netE = networks.define_network('Encoder', cfg)
    netS = networks.define_network('Encoder', cfg)
    netG = networks.define_network('Generator', cfg)
    sd = torch.load(ckpt, map_location='cpu', weights_only=True)
    for n, m in (('netE', netE), ('netS', netS), ('netG', netG)):
        m.load_state_dict(sd[n]); m.eval().to(device)
    return netE, netS, netG
