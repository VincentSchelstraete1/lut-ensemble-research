"""Pick a device, make it repeatable, and record what was actually used."""
import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
CHOICES = ('cpu', 'cuda', 'auto', 'mps')


def setup(name='auto', threads=4):
    """Return a torch.device. `auto` means CUDA if present, else CPU, and never MPS.

    Results repeat bit for bit only on the same machine, device, thread count and library
    versions. Do not expect CPU and CUDA runs to match beyond rounding.
    """
    if name not in CHOICES:
        raise ValueError(f'Unknown device {name!r}, use one of {CHOICES}')
    # Must be set before the first CUDA matrix product for deterministic CUDA kernels.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if name == 'auto':
        name = 'cuda' if torch.cuda.is_available() else 'cpu'
    if name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('--device cuda requested, but this PyTorch build sees no CUDA device')
    if name == 'mps':
        if not torch.backends.mps.is_available():
            raise RuntimeError('--device mps requested, but MPS is not available')
        print('WARNING: MPS is experimental and unverified. See docs/DEVICES.md.', file=sys.stderr)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    return torch.device(name)


def git(*args):
    try:
        return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def provenance(device):
    """Code, environment and hardware of this process, for every record we write."""
    device = torch.device(device)
    status = git('status', '--porcelain')
    info = dict(commit=git('rev-parse', 'HEAD'), dirty=None if status is None else bool(status),
                command=sys.argv, python=sys.version, platform=platform.platform(),
                machine=platform.machine(), device=device.type, threads=torch.get_num_threads(),
                versions={k: version(k) for k in ('torch', 'brevitas', 'numpy', 'pandas', 'scikit-learn')})
    if device.type == 'cuda':
        info['gpu'] = dict(name=torch.cuda.get_device_name(device), cuda=torch.version.cuda,
                           cudnn=torch.backends.cudnn.version())
    return info
