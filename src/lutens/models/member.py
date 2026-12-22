"""The layer stack that all three published architectures share.

Follows JetSubstructureNeqModel in the LogicNets, PolyLUT and NeuraLUT repositories
(Copyright (C) 2021 Xilinx, Inc, Apache-2.0). Those three files differ only in how a neuron
computes, so that part is passed in as `neuron`. Random draws happen only inside `neuron`,
in the original order, so the same seed gives the same initial weights as the original code.
"""
import torch.nn as nn
from brevitas.core.quant import QuantType
from brevitas.core.scaling import ScalingImplType
from brevitas.nn import QuantHardTanh, QuantReLU

from logicnets.nn import ScalarBiasScale
from logicnets.quant import QuantBrevitasActivation

INT = dict(quant_type=QuantType.INT, scaling_impl_type=ScalingImplType.PARAMETER)


def signed_quant(bits, max_val, pre, post=()):
    return QuantBrevitasActivation(QuantHardTanh(bit_width=bits, max_val=max_val, narrow_range=False, **INT),
                                   pre_transforms=list(pre), post_transforms=list(post))


def input_quant(features, bits, before=()):
    """BatchNorm, a learned shift, then a signed quantizer. Used for shared and member inputs."""
    return signed_quant(bits, 1.0, [*before, nn.BatchNorm1d(features),
                                    ScalarBiasScale(scale=False, bias_init=-0.25)])


class LayeredMember(nn.Module):
    """One network: features -> hidden_layers -> class scores, each layer quantized."""

    def __init__(self, spec, output_bits, neuron, input_transforms=(), output_bias_scale=True):
        super().__init__()
        widths = [spec['input_length'], *spec['hidden_layers'], spec['output_length']]
        layers = []
        for i, (n_in, n_out) in enumerate(zip(widths, widths[1:])):
            first, last = i == 0, i == len(widths) - 2
            if first and last:
                raise ValueError('At least one hidden layer is required')
            bn = nn.BatchNorm1d(n_out)
            if last:
                out = signed_quant(output_bits, 1.33, [bn],
                                   [ScalarBiasScale(bias_init=0.33)] if output_bias_scale else [])
            else:
                out = QuantBrevitasActivation(
                    QuantReLU(bit_width=spec['hidden_bitwidth'], max_val=1.61, **INT), pre_transforms=[bn])
            into = (input_quant(n_in, spec['input_bitwidth'], input_transforms) if first
                    else layers[-1].output_quant)
            fan_in = spec['input_fanin' if first else 'output_fanin' if last else 'hidden_fanin']
            layers.append(neuron(n_in, n_out, fan_in, into, out, first))
        self.module_list = nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.module_list:
            x = layer(x)
        return x
