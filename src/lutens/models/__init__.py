"""Architectures and ensembles.

An architecture is a function that builds one member network. Everything else (shared input and
output layers, training, caching, pruning, combining) works on any registered architecture.
See docs/DEVELOPER_GUIDE.md for a worked example of adding one.
"""
import importlib
import pkgutil
from dataclasses import dataclass
from typing import Callable, NamedTuple

import torch

COMMON_KEYS = ('input_length', 'output_length', 'hidden_layers', 'input_bitwidth', 'hidden_bitwidth',
               'output_bitwidth', 'input_fanin', 'hidden_fanin', 'output_fanin')


class LayerInfo(NamedTuple):
    """What hardware estimation needs to know about one layer of truth tables."""
    inputs: torch.Tensor   # [neurons, fan_in] indices into the previous layer
    input_bits: int        # per input
    output_bits: int       # per neuron


def describe_layers(member):
    """LayerInfo for each layer of a LayeredMember."""
    out = []
    for layer in member.module_list:
        if hasattr(layer, 'imask'):
            inputs = layer.imask
        else:
            mask = layer.fc.mask()
            inputs = mask.nonzero()[:, 1].view(layer.out_features, -1)
        bits = [int(q.get_scale_factor_bits()[1]) for q in (layer.input_quant, layer.output_quant)]
        out.append(LayerInfo(inputs.detach().cpu(), *bits))
    return out


@dataclass(frozen=True)
class Architecture:
    name: str
    # build(spec, output_bits) -> nn.Module mapping [rows, input_length] to quantized
    # [rows, output_length] scores. Must draw all randomness from torch/numpy global generators.
    build: Callable
    # Extra spec keys this architecture needs, on top of COMMON_KEYS.
    keys: tuple = ()
    # describe(member) -> [LayerInfo], first layer first. Return None if unknown.
    describe: Callable = describe_layers


ARCHITECTURES = {}


def register(architecture):
    if architecture.name in ARCHITECTURES:
        raise ValueError(f'Architecture {architecture.name!r} is already registered')
    ARCHITECTURES[architecture.name] = architecture


def architecture(name):
    if name not in ARCHITECTURES:
        raise ValueError(f'Unknown architecture {name!r}, known: {sorted(ARCHITECTURES)}')
    return ARCHITECTURES[name]


def check_spec(spec):
    missing = {*COMMON_KEYS, *architecture(spec.get('architecture')).keys} - set(spec)
    if missing:
        raise ValueError(f'Model spec lacks {sorted(missing)}')
    return spec


# Importing a module in this folder registers its architecture.
for _module in pkgutil.iter_modules(__path__):
    importlib.import_module(f'{__name__}.{_module.name}')
