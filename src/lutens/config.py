"""Read a baseline YAML file and turn it into the complete configuration of one run."""
from pathlib import Path

import yaml

from .device import ROOT
from .models import check_spec
from .models.ensemble import LAYOUTS, SHARED_KEYS
from .plan import SMOKE_EPOCHS  # noqa: F401 (used by the command line)

# The published optimizer and schedule, identical in all three repositories.
RECIPE = dict(optimizer='AdamW', betas=[0.5, 0.999], schedule='CosineAnnealingWarmRestarts',
              period_epochs=100, loss='cross_entropy')


def read_baseline(path):
    b = yaml.safe_load(Path(path).read_text())
    unknown = set(b) - {'name', 'architecture', 'source', 'notes', 'model', 'training'}
    if unknown:
        raise ValueError(f'{path}: unknown keys {sorted(unknown)}')
    b['model'] = dict(b['model'], architecture=b['architecture'])
    check_spec(b['model'])
    return b


def run_config(path, members, seed, epochs, layout='hybrid', protocol='jsc-cernbox-v2', smoke=False,
               aggregation='sum', snapshot_every=0):
    """Everything that determines a training run, except code version and device."""
    b = read_baseline(path)
    if layout not in LAYOUTS or aggregation not in ('sum', 'mean'):
        raise ValueError('Unknown layout or aggregation')
    if layout == 'hybrid' and set(SHARED_KEYS) - set(b['model']):
        raise ValueError(f'{path} lacks {sorted(set(SHARED_KEYS) - set(b["model"]))} for a hybrid ensemble')
    if layout == 'single' and members != 1:
        raise ValueError('The single layout has one member. Train several seeds to form a pool.')
    if min(members, seed, epochs) < 1 or snapshot_every < 0:
        raise ValueError('members, seed and epochs must be positive')
    path = Path(path).resolve()
    t = b['training']
    return dict(
        name=b['name'], layout=layout, specs=[b['model']] * members, seed=seed, protocol=protocol, smoke=smoke,
        # Batch order has its own generator, so it is the same at every ensemble size.
        training=dict(RECIPE, epochs=epochs, batch_size=t['batch_size'], learning_rate=t['learning_rate'],
                      weight_decay=t['weight_decay'], aggregation=aggregation, shuffle_seed=seed + 10000,
                      snapshot_every=snapshot_every),
        baseline=str(path.relative_to(ROOT)) if ROOT in path.parents else str(path))
