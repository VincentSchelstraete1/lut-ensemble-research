import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import yaml
from torch.nn.functional import cross_entropy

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


def warmed(model, steps=60):
    """Train briefly on a learnable toy task, so that quantized outputs vary.

    Untrained members output almost constant codes, and then wrong code can pass by accident.
    """
    x, _ = synthetic(1024, 21)
    y = (x[:, :5] + .5 * x[:, 5:10]).argmax(1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model.train()
    for _ in range(steps):
        optimizer.zero_grad()
        cross_entropy(model(x), y).backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        s = model.member_scores(x)
    for i in range(s.size(1)):
        if len(s[:, i].unique()) < 2 or len(s[:, i].argmax(1).unique()) < 2:
            raise AssertionError(f'Test model is degenerate: member {i} has constant output')
    return model
