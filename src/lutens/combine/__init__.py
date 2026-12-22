"""Combiners: turn [rows, members, classes] scores into [rows, classes] scores.

A combiner without `fit` has no parameters. One with `fit` is fitted by the framework on the
`combine` role only, after members are chosen, and its parameters are frozen with the choice.
Add a file to this folder to add a combiner. See docs/DEVELOPER_GUIDE.md.
"""
import importlib
import pkgutil
from dataclasses import dataclass
from typing import Callable, Optional

COMBINERS = {}


@dataclass(frozen=True)
class Combiner:
    name: str
    # combine(scores, params, members) -> [rows, classes]. `members` is the metadata list
    # (scale, offset, bits, ...), in the same order as the scores.
    combine: Callable
    # fit(scores, labels, members) -> JSON-serializable params
    fit: Optional[Callable] = None
    # True if the result ranks classes exactly like the sum of integer codes, for members that
    # share one scale. Ties are then detected on exact integers.
    sums_codes: bool = False
    # luts(members, classes) -> estimated LUTs of the combining circuit, or None if unknown
    luts: Callable = lambda members, classes: None


def register(combiner):
    if combiner.name in COMBINERS:
        raise ValueError(f'Combiner {combiner.name!r} is already registered')
    COMBINERS[combiner.name] = combiner


def combiner(name):
    if name not in COMBINERS:
        raise ValueError(f'Unknown combiner {name!r}, known: {sorted(COMBINERS)}')
    return COMBINERS[name]


def one_scale(members):
    return len({(m['scale'], m['offset'], m['bits']) for m in members}) == 1


for _module in pkgutil.iter_modules(__path__):
    importlib.import_module(f'{__name__}.{_module.name}')
