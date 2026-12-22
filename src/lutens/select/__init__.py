"""Selectors: choose which k members of a pool to keep.

    @selector('my_method')
    def my_method(p, k):
        ...
        return positions        # k distinct integers in 0..p.n_members-1

`p` is a Problem. It only ever holds rows of the `select` role. The framework freezes the
choice, then measures it on other rows. Add a file to this folder to add a selector, and see
docs/DEVELOPER_GUIDE.md.
"""
import importlib
import pkgutil
from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
from torch.nn.functional import cross_entropy

from ..combine import COMBINERS, Combiner
from ..metrics import tie_split_accuracy
from ..models.ensemble import member_ids

SELECTORS = {}


@dataclass(frozen=True)
class Problem:
    scores: torch.Tensor               # float [rows, members, classes]
    codes: torch.Tensor                # the same as integers
    labels: torch.Tensor               # [rows]
    members: list                      # metadata per member: architecture, seed, scale, bits, ...
    combiner: Combiner = field(default_factory=lambda: COMBINERS['sum'])
    costs: Optional[list] = None       # estimated LUTs per member, None where unknown
    circuit_cost: Callable = lambda positions: None   # estimated LUTs of a whole pruned circuit, or None

    @property
    def n_members(self):
        return self.scores.size(1)

    def logits(self, positions):
        # Sorted order keeps floating-point sums independent of the caller's order.
        p = member_ids(positions, self.n_members)
        return self.combiner.combine(self.scores[:, p], None, [self.members[i] for i in p])

    def loss(self, positions):
        """Cross-entropy of the combined subset. Lower is better."""
        return cross_entropy(self.logits(positions), self.labels).item()

    def accuracy(self):
        """Tie-split accuracy of each member alone, in 0..1."""
        return tie_split_accuracy(self.scores, self.labels).tolist()


def selector(name):
    def add(function):
        if name in SELECTORS:
            raise ValueError(f'Selector {name!r} is already registered')
        SELECTORS[name] = function
        return function
    return add


def choose(spec, problem, k):
    """Run a selector given as 'name' or 'name:option=integer,...', e.g. 'random:seed=3'."""
    name, _, options = spec.partition(':')
    if name not in SELECTORS:
        raise ValueError(f'Unknown selector {name!r}, known: {sorted(SELECTORS)}')
    if not 1 <= k <= problem.n_members:
        raise ValueError(f'Cannot keep {k} of {problem.n_members} members')
    if problem.combiner.fit:
        raise ValueError('Selection needs a combiner without fitted parameters, because the rows for '
                         'fitting one are kept separate')
    kwargs = {key: int(value) for key, value in (o.split('=') for o in options.split(',') if o)}
    chosen = member_ids([int(i) for i in SELECTORS[name](problem, k, **kwargs)], problem.n_members)
    if len(chosen) != k:
        raise ValueError(f'{spec} returned {len(chosen)} members instead of {k}')
    return chosen


for _module in pkgutil.iter_modules(__path__):
    importlib.import_module(f'{__name__}.{_module.name}')
