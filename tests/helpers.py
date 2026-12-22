import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import yaml

from lutens.config import read_baseline

ROOT = Path(__file__).resolve().parents[1]
BASELINES = {p.stem + '-' + p.parent.name: p for p in sorted((ROOT / 'configs').glob('*/*.yml'))}


def synthetic(rows=512, seed=0):
    """Normally distributed features and random labels. No study data."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, 16, generator=g) * 1.5, torch.randint(0, 5, (rows,), generator=g)


def specs(name, members):
    return [read_baseline(BASELINES[name])['model']] * members


def archived(name):
    return yaml.safe_load((ROOT / read_baseline(BASELINES[name])['source']).read_text())


def original(arch, config, seed, members, x, y, steps=0, weights=None, device='cpu'):
    """Result of the unmodified original code, computed in a separate process."""
    with tempfile.TemporaryDirectory() as d:
        request, result = Path(d, 'request.pt'), Path(d, 'result.pt')
        torch.save(dict(config=config, seed=seed, members=members, x=x, y=y, steps=steps,
                        weights=weights, device=device), request)
        p = subprocess.run([sys.executable, str(ROOT / 'tests/original_worker.py'), arch, str(request),
                            str(result)], capture_output=True, text=True)
        if p.returncode:
            raise RuntimeError(p.stderr)
        return torch.load(result)


def equal(test, a, b, what=''):
    test.assertEqual(set(a), set(b), what)
    for k in a:
        test.assertTrue(torch.equal(a[k].cpu(), b[k].cpu()), f'{what} differs at {k}')
