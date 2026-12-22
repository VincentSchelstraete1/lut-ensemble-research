"""PolyLUT: every neuron is linear in all monomials of its inputs up to a fixed degree.

Port of SparseLinear and SparseLinearNeq from PolyLUT 6ca2a186, src/logicnets/nn.py.
PolyLUT is a derivative work of LogicNets (Copyright (C) 2021 Xilinx, Inc), Apache-2.0.
Changes: the hard-coded CUDA calls are gone, so tensors stay on the model's device, and the
truth-table code is inherited from the frozen NeuraLUT neuron, where it is the same apart from
device handling. The unmodified original is in reference/polylut.
"""
import itertools

import numpy as np
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter

from logicnets.nn import FeatureMask, SparseLinearNeq

from . import Architecture, register
from .member import LayeredMember


def monomials(fan_in, degree):
    """Exponents, one row per monomial of degree 1..degree, in the original order."""
    terms = [t for d in range(1, degree + 1)
             for t in itertools.combinations_with_replacement(range(fan_in), d)]
    powers = torch.zeros(len(terms), fan_in)
    for row, term in zip(powers, terms):
        for i in term:
            row[i] += 1
    return powers


class NeuronWeights(nn.Linear):
    """One weight per neuron and monomial."""

    def __init__(self, in_features, out_features, n_terms):
        # The original first draws an ordinary Linear layer, keeps only its bias, then draws the
        # real weight twice. All draws are kept so that a seed gives the original weights.
        super().__init__(in_features, out_features)
        limit = 1.0 / np.sqrt(n_terms)
        self.weight = Parameter(torch.randn(out_features, n_terms))
        self.weight.data.uniform_(-limit, limit)

    def forward(self, x):
        return (x * self.weight).sum(dim=-1) + self.bias


class PolyLinearNeq(SparseLinearNeq):
    """Inherits only the lookup-table methods. Weights and forward pass are PolyLUT's."""

    def __init__(self, in_features, out_features, fan_in, degree, input_quant, output_quant, first):
        nn.Module.__init__(self)
        powers = monomials(fan_in, degree)
        imask = FeatureMask(in_features, out_features, fan_in=fan_in, gpu=False)
        self.in_features = in_features
        self.out_features = out_features
        self.fan_in = fan_in
        self.input_quant = input_quant
        self.fc = NeuronWeights(in_features, out_features, len(powers))
        self.output_quant = output_quant
        self.mask = Parameter(powers, requires_grad=False)
        self.imask = Parameter(imask, requires_grad=False)
        self.is_lut_inference = False
        self.neuron_truth_tables = None
        self.apply_input_quant = first
        self.apply_output_quant = True

    def neurons(self, x):
        """[rows, neurons, fan_in] -> [rows, neurons]"""
        return self.fc(x.unsqueeze(dim=-2).pow(self.mask).prod(dim=-1))

    def forward(self, x):
        if self.is_lut_inference:
            return self.lut_forward(x)
        if self.apply_input_quant:
            x = self.input_quant(x)
        x = self.neurons(x[:, self.imask])
        return self.output_quant(x) if self.apply_output_quant else x

    def forward_to_fill_luts(self, x):
        """Every neuron sees the same [states, fan_in] rows."""
        x = self.neurons(x.unsqueeze(1).expand(-1, self.out_features, -1))
        return self.output_quant(x) if self.apply_output_quant else x


def build(spec, output_bits):
    def neuron(n_in, n_out, fan_in, input_quant, output_quant, first):
        return PolyLinearNeq(n_in, n_out, fan_in, spec['degree'], input_quant, output_quant, first)

    return LayeredMember(spec, output_bits, neuron, input_transforms=[nn.Dropout(p=spec['input_dropout'])])


register(Architecture('polylut', build, keys=('degree', 'input_dropout')))
