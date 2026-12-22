"""LogicNets: every neuron is a sparse linear unit.

The frozen library already contains this neuron as SparseLinearNeq_mask, because NeuraLUT and
PolyLUT use it for their shared layers. tests/test_originals.py checks it against LogicNets 26260fb3.
"""
from logicnets.nn import RandomFixedSparsityMask2D, SparseLinearNeq_mask

from . import Architecture, register
from .member import LayeredMember


def build(spec, output_bits):
    uniform = spec['uniform_connectivity']

    def neuron(n_in, n_out, fan_in, input_quant, output_quant, first):
        mask = RandomFixedSparsityMask2D(
            n_in, n_out, fan_in=fan_in,
            uniform_input_connectivity=uniform or (first and spec['uniform_input_connectivity']))
        return SparseLinearNeq_mask(n_in, n_out, input_quant=input_quant, output_quant=output_quant,
                                    sparse_linear_kws=dict(mask=mask), apply_input_quant=first)

    return LayeredMember(spec, output_bits, neuron, output_bias_scale=spec['post_transform_output'])


register(Architecture('logicnets', build, keys=('uniform_connectivity', 'uniform_input_connectivity',
                                                'post_transform_output')))
