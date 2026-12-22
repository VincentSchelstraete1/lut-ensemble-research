"""Ensembles of members, in the AmigoLUT layout or as one plain network.

HybridEnsemble: shared input quantizer and routing -> members -> shared output quantizer -> scores.
Attribute names and construction order match AveragingJetNeqModel in all three source
repositories, so their hybrid checkpoints, and this project's earlier NeuraLUT ones, load strictly.
"""
import contextlib
import random
from numbers import Integral

import numpy as np
import torch
import torch.nn as nn

from logicnets.nn import RandomFixedSparsityMask2D, SparseLinearNeq_mask

from . import architecture, check_spec
from .member import input_quant, signed_quant

SHARED_KEYS = ('shared_input_bitwidth', 'shared_output_bitwidth', 'output_bitwidth', 'shared_output_fanin')


def member_ids(ids, n):
    """Validated, sorted member positions."""
    ids = list(ids)
    if (not ids or any(isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < n for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError(f'Use distinct member positions in 0..{n - 1} and keep at least one, got {ids}')
    return sorted(map(int, ids))


class Ensemble(nn.Module):
    """Common interface: member_scores(x) -> [rows, members, classes]."""
    specs: list

    @property
    def n_members(self):
        return len(self.specs)

    def forward(self, x):
        return self.member_scores(x).sum(dim=1)


class HybridEnsemble(Ensemble):
    """`specs` has one model spec per member. They may name different architectures."""

    def __init__(self, specs):
        super().__init__()
        self.specs = [check_spec(dict(s)) for s in specs]
        first = self.specs[0]
        for key in ('input_length', 'output_length', 'shared_input_bitwidth', 'output_bitwidth',
                    'shared_output_fanin'):
            if any(s[key] != first[key] for s in self.specs):
                raise ValueError(f'All members of one hybrid ensemble must agree on {key}')
        if first['shared_output_fanin'] != 1:
            raise ValueError('Only a diagonal shared output keeps members independent')
        n, n_in, n_out = len(self.specs), first['input_length'], first['output_length']
        self.n_in, self.n_out = n_in, n_out
        # Construction order matters: members first, then shared input, then shared output.
        self.ensemble = nn.ModuleList(
            [architecture(s['architecture']).build(s, s['shared_output_bitwidth']) for s in self.specs])
        self.input_quant = input_quant(n_in, first['shared_input_bitwidth'])
        routing = RandomFixedSparsityMask2D(n_in, n_in * n, fan_in=1, uniform_input_connectivity=True)
        self.input_quant_layer = SparseLinearNeq_mask(
            n_in, n_in * n, input_quant=self.input_quant, output_quant=None, apply_output_quant=False,
            sparse_linear_kws=dict(mask=routing))
        self.ensemble.insert(0, self.input_quant_layer)
        common = signed_quant(first['output_bitwidth'], 1.33, [nn.BatchNorm1d(n_out * n)])
        diagonal = RandomFixedSparsityMask2D(n_out * n, n_out * n, fan_in=1, diagonal_mask=True)
        self.output_quant_layer = SparseLinearNeq_mask(
            n_out * n, n_out * n, input_quant=None, output_quant=common, apply_input_quant=False,
            sparse_linear_kws=dict(mask=diagonal))
        self.ensemble.append(self.output_quant_layer)

    @property
    def members(self):
        return list(self.ensemble[1:-1])

    def member_scores(self, x):
        inputs = self.ensemble[0](x).split(self.n_in, dim=1)
        outputs = torch.cat([net(part) for net, part in zip(self.members, inputs)], dim=1)
        return self.ensemble[-1](outputs).view(-1, self.n_members, self.n_out)

    def score_format(self):
        """(scale, offset, bits) per member: score = code * scale + offset."""
        scale, bits = self.output_quant_layer.output_quant.get_scale_factor_bits()
        return [(float(scale), 0.0, int(bits))] * self.n_members

    @torch.no_grad()
    def keep(self, ids):
        """A physically smaller ensemble holding copies of the chosen members only."""
        ids = member_ids(ids, self.n_members)
        with isolated_rng():
            small = HybridEnsemble([self.specs[i] for i in ids])
        for net, i in zip(small.members, ids):
            net.load_state_dict(self.members[i].state_dict())
        # Each member owns n_in routing rows that all still see the full original input.
        rows = [i * self.n_in + j for i in ids for j in range(self.n_in)]
        state = self.input_quant_layer.state_dict()
        for key in ('fc.weight', 'fc.bias', 'fc.mask.mask'):
            state[key] = state[key][rows]
        small.input_quant_layer.load_state_dict(state)
        # The output map is diagonal, and its BatchNorm works per channel.
        rows = [i * self.n_out + j for i in ids for j in range(self.n_out)]
        state = self.output_quant_layer.state_dict()
        for key in ('fc.weight', 'fc.mask.mask'):
            state[key] = state[key][rows][:, rows]
        for key in ('fc.bias', *(f'output_quant.pre_transforms.0.{k}'
                                 for k in ('weight', 'bias', 'running_mean', 'running_var'))):
            state[key] = state[key][rows]
        small.output_quant_layer.load_state_dict(state)
        return small.to(self.input_quant_layer.fc.weight.device).train(self.training)


class SingleNetwork(Ensemble):
    """One member without shared layers: the published standalone models, or a pool member."""

    def __init__(self, specs):
        super().__init__()
        if len(specs) != 1:
            raise ValueError('The single layout holds one member. Train several runs to form a pool.')
        self.specs = [check_spec(dict(specs[0]))]
        self.network = architecture(self.specs[0]['architecture']).build(
            self.specs[0], self.specs[0]['output_bitwidth'])

    @property
    def members(self):
        return [self.network]

    def member_scores(self, x):
        return self.network(x).unsqueeze(1)

    def score_format(self):
        quant = self.network.module_list[-1].output_quant
        scale, bits = quant.get_scale_factor_bits()
        # The learned output transform is x -> (x + bias) * weight.
        offset, factor = 0.0, 1.0
        for t in quant.post_transforms:
            factor, offset = float(t.weight), float(t.bias)
        return [(float(scale) * factor, offset * factor, int(bits))]

    def keep(self, ids):
        member_ids(ids, 1)
        with isolated_rng():
            copy = SingleNetwork(self.specs)
        copy.load_state_dict(self.state_dict())
        return copy.to(next(self.parameters()).device).train(self.training)


LAYOUTS = dict(hybrid=HybridEnsemble, single=SingleNetwork)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@contextlib.contextmanager
def isolated_rng():
    """Building a model draws random numbers. Keep the caller's generators unchanged."""
    states = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        yield
    finally:
        random.setstate(states[0])
        np.random.set_state(states[1])
        torch.set_rng_state(states[2])


def build(specs, seed, layout='hybrid'):
    """Seed all generators and build on the CPU, so initial weights never depend on the device."""
    seed_all(seed)
    return LAYOUTS[layout](specs)
