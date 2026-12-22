"""Rough LUT estimates that count only logic the outputs can reach.

Fixes three problems of the library's lut_cost():
- it reads fc.mask, which NeuraLUT and PolyLUT layers do not have, so it fails for them;
- it counts every neuron, although synthesis removes those that no output uses;
- the LogicNets formula LUTCost(X, Y) = Y/3 * (2**(X-4) - (-1)**X) gives 0 for X = 4 inputs and
  fractions below 6. Any function of up to 6 bits takes one 6-input LUT per output bit.

These are estimates before logic optimization. Vivado can merge and simplify further.
"""
from ..combine import combiner as get_combiner
from ..models import architecture
from . import HardwareReport, backend

METHOD = 'LUTCost over reachable neurons (lutens.hardware.estimate)'


def lut_cost(input_bits, output_bits):
    """6-input LUTs for one arbitrary function of `input_bits` bits."""
    if input_bits <= 6:
        return output_bits
    return output_bits / 3 * (2 ** (input_bits - 4) - (-1) ** input_bits)


def reachable(layers):
    """Reachable neurons per layer and the reachable inputs, walking back from all outputs."""
    live = list(range(len(layers[-1].inputs)))
    counts = []
    for layer in reversed(layers):
        counts.append(len(live))
        live = sorted(set(layer.inputs[live].flatten().tolist()))
    return counts[::-1], live


def member_parts(model, i):
    """{part: LUTs} for member i, or None if its architecture has no layer description."""
    spec = model.specs[i]
    layers = architecture(spec['architecture']).describe(model.members[i])
    if layers is None:
        return None
    counts, inputs = reachable(layers)
    parts = dict(neurons=sum(n * lut_cost(l.input_bits * l.inputs.size(1), l.output_bits)
                             for n, l in zip(counts, layers)))
    if hasattr(model, 'input_quant'):
        # Each member requantizes the shared input codes it uses, and its outputs to the common scale.
        shared_bits = int(model.input_quant.get_scale_factor_bits()[1])
        common_bits = model.score_format()[i][2]
        parts['input_alignment'] = len(inputs) * lut_cost(shared_bits, layers[0].input_bits)
        parts['output_alignment'] = counts[-1] * lut_cost(layers[-1].output_bits, common_bits)
    return parts


@backend('estimate')
def estimate(model, positions=None, combiner='sum'):
    """Estimated report for the circuit that keeps only `positions` of one trained ensemble."""
    positions = list(range(model.n_members)) if positions is None else sorted(positions)
    parts = [member_parts(model, i) for i in positions]
    components = {}
    if all(p is not None for p in parts):
        for name in parts[0]:
            components[name] = sum(p[name] for p in parts)
    else:
        components['neurons'] = None
    members = [dict(zip(('scale', 'offset', 'bits'), model.score_format()[i])) for i in positions]
    components['combiner'] = (0 if len(positions) == 1 and get_combiner(combiner).sums_codes
                              else get_combiner(combiner).luts(members, model.specs[0]['output_length']))
    known = all(v is not None for v in components.values())
    return HardwareReport(
        stage='estimated', scope='circuit', source=METHOD, components=components,
        luts=sum(components.values()) if known else None,
        members=[dict(position=i, architecture=model.specs[i]['architecture'], luts=None if p is None else sum(p.values()),
                      flip_flops=None) for i, p in zip(positions, parts)],
        includes=['kept members', 'input and output alignment', 'combiner'],
        excludes=['quantizing raw inputs', 'choosing the winning class', 'registers'],
        notes=['Inputs are assumed to arrive already quantized, as in AmigoLUT.',
               'No argmax or tie-breaking logic is included.'])


def member_costs(model):
    """Estimated LUTs each member adds, without the combiner. None where unknown."""
    parts = [member_parts(model, i) for i in range(model.n_members)]
    return [None if p is None else sum(p.values()) for p in parts]
