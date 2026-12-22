"""Pick a device, make it repeatable, and record what was actually used."""
import csv
import hashlib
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
                           cudnn=torch.backends.cudnn.version(),
                           memory_bytes=torch.cuda.get_device_properties(device).total_memory,
                           visible=os.environ.get('CUDA_VISIBLE_DEVICES'), **physical_gpu(device.index or 0))
    return info


def physical_gpu(position):
    """Which card of the machine this is, from nvidia-smi. Values are None where that is not certain."""
    unknown = dict(index=None, uuid=None, driver=None)
    try:
        text = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,driver_version', '--format=csv,noheader'],
                                       text=True, stderr=subprocess.DEVNULL, timeout=20)
        cards = [dict(zip(unknown, (int(i), u.strip(), d.strip()))) for i, u, d in csv.reader(text.strip().splitlines())]
    except (OSError, subprocess.SubprocessError, ValueError):
        return unknown
    driver = dict(unknown, driver=cards[0]['driver']) if cards else unknown
    visible = os.environ.get('CUDA_VISIBLE_DEVICES')
    chosen = [v.strip() for v in visible.split(',')] if visible else [str(c['index']) for c in cards]
    # CUDA numbers cards by speed unless told to follow nvidia-smi, so numbers are only safe then or with one card.
    if len(cards) > 1 and os.environ.get('CUDA_DEVICE_ORDER') != 'PCI_BUS_ID' and not chosen[0].startswith('GPU-'):
        return driver
    if position < len(chosen):
        for c in cards:
            if chosen[position] == str(c['index']) or (chosen[position].startswith('GPU-') and c['uuid'].startswith(chosen[position])):
                return c
    return driver


def training_code():
    """One hash over the source files that decide what training computes."""
    src = ROOT / 'src'
    files = [*(src / 'logicnets').rglob('*.py'), *(src / 'lutens/models').rglob('*.py'),
             *(src / 'lutens' / f'{n}.py' for n in ('config', 'data', 'device', 'metrics', 'train'))]
    h = hashlib.sha256()
    for f in sorted(files):
        h.update(f'{f.relative_to(src).as_posix()}\0'.encode() + f.read_bytes() + b'\0')
    return h.hexdigest()
