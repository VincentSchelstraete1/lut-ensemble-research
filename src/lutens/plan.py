"""Read experiment plans. Used by `lutens queue` and by the dashboard, so it needs no PyTorch.

A plan names every combination of configs, members and seeds. `question`, `hypothesis` and `decision` are
free text for people: write them before the runs start.
"""
from itertools import product
from pathlib import Path

import yaml

NEEDED = {'out', 'configs', 'members', 'seeds'}
TEXTS = {'question', 'hypothesis', 'decision'}
KEYS = NEEDED | TEXTS | {'epochs', 'layout', 'aggregation', 'snapshot_every', 'smoke'}
SMOKE_EPOCHS = 20


def read(path):
    """The plan with every default filled in."""
    p = yaml.safe_load(Path(path).read_text())
    if not isinstance(p, dict) or set(p) - KEYS or not NEEDED <= set(p):
        raise ValueError(f'{path}: needs {sorted(NEEDED)}, and allows only {sorted(KEYS)}')
    smoke = bool(p.get('smoke', False))
    defaults = dict(layout='hybrid', aggregation='sum', snapshot_every=0, epochs=SMOKE_EPOCHS if smoke else None)
    p = {**defaults, **p, 'smoke': smoke}
    if not p['epochs']:
        raise ValueError(f'{path}: epochs is missing. There is no default budget.')
    if not all(isinstance(p[k], list) and p[k] for k in ('configs', 'members', 'seeds')):
        raise ValueError(f'{path}: configs, members and seeds must be lists')
    return p


def runs(plan):
    """One dict per run: name, config, members, seed. One seed is finished for every size before the next starts."""
    out = []
    for seed, config, n in product(plan['seeds'], map(Path, plan['configs']), plan['members']):
        single = '-single' if plan['layout'] == 'single' else ''
        out.append(dict(name=f'{config.parent.name}-{config.stem}-n{n}{single}-s{seed}', config=str(config), members=n, seed=seed))
    if len({r['name'] for r in out}) != len(out):
        raise ValueError('Two runs of the plan would have the same name')
    return out


def options(plan, r):
    """Arguments of `lutens train` for one run, without the output folder."""
    return ['--config', r['config'], '--members', str(r['members']), '--seed', str(r['seed']), '--epochs', str(plan['epochs']),
            '--layout', plan['layout'], '--aggregation', plan['aggregation'], '--snapshot-every', str(plan['snapshot_every']),
            *(['--smoke'] if plan['smoke'] else [])]
