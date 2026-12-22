"""NeuraLUT: every neuron is a small residual MLP over its few inputs.

The neuron itself is the verified one in the frozen src/logicnets library.
"""
from logicnets.nn import FeatureMask, SparseLinearNeq

from . import Architecture, register
from .member import LayeredMember


def build(spec, output_bits):
    def neuron(n_in, n_out, fan_in, input_quant, output_quant, first):
        # gpu=False only means "create on the CPU". The whole model moves with .to(device).
        imask = FeatureMask(n_in, n_out, fan_in=fan_in, gpu=False)
        return SparseLinearNeq(n_in, n_out, input_quant=input_quant, output_quant=output_quant,
                               imask=imask, fan_in=fan_in, width_n=spec['width_n'], apply_input_quant=first)

    return LayeredMember(spec, output_bits, neuron)


register(Architecture('neuralut', build, keys=('width_n',)))
