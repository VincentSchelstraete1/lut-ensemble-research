"""One circuit description for every architecture: lookup tables, registers and an adder.

After training, each neuron is a truth table, so nothing below depends on the architecture. The
Verilog writer, the cost report and the reference evaluation all read this description.

Boundary, as in AmigoLUT: inputs arrive already quantized, outputs are one integer sum per class.

Numbers: signed codes are two's complement and hidden (ReLU) codes are unsigned. In a table address
the first input holds the highest bits. In every port, item 0 holds the lowest bits.

Timing: one register before every table layer. Hybrid ensembles have one more after the sum. Members
with fewer layers wait in extra registers, so all codes of one input reach the adder together.
"""
import contextlib
import io
from dataclasses import dataclass, field

import numpy as np
import torch

from ..combine import combiner as get_combiner
from ..models.ensemble import HybridEnsemble, member_ids
from ..models.tables import use_tables
from . import HardwareReport, backend
from .estimate import lut_cost


@dataclass(frozen=True)
class Layer:
    kind: str             # input_alignment, neurons or output_alignment
    neurons: tuple        # original neuron numbers of the tables that are kept
    inputs: np.ndarray    # [tables, fan_in] positions in the previous layer, or in the used features
    in_bits: int          # per input
    out_bits: int
    tables: np.ndarray    # [tables, 2 ** (fan_in * in_bits)] output bit patterns
    total: int            # tables before unreachable ones were removed

    @property
    def address_bits(self):
        return self.inputs.shape[1] * self.in_bits

    @property
    def width(self):
        return len(self.neurons) * self.out_bits

    def luts(self):
        return len(self.neurons) * lut_cost(self.address_bits, self.out_bits)


@dataclass(frozen=True)
class Member:
    position: int         # in the trained ensemble
    architecture: str
    layers: tuple


@dataclass(frozen=True)
class Circuit:
    members: tuple
    features: int
    in_bits: int
    used: tuple           # features that some kept member reads
    classes: int
    summed: bool          # False for a plain network, whose codes are the output
    winner: bool = False  # also output the winning class, one cycle later
    source: dict = field(default_factory=dict)

    @property
    def code_bits(self):
        return self.members[0].layers[-1].out_bits

    @property
    def sum_bits(self):
        """Smallest signed width that holds every possible sum, so it cannot overflow."""
        return sum_width(self.code_bits, len(self.members))

    @property
    def depth(self):
        return max(len(m.layers) for m in self.members)

    @property
    def latency(self):
        """Clock edges from an input to its sums. A new input is accepted on every edge."""
        return self.depth + self.summed

    def delay(self, member):
        return self.depth - len(member.layers)

    def member_flip_flops(self, m):
        return sum(l.width for l in m.layers[:-1]) + self.delay(m) * m.layers[-1].width

    def flip_flops(self):
        """Register bits per part, exactly as written in the Verilog."""
        return dict(input_registers=len(self.used) * self.in_bits,
                    member_registers=sum(map(self.member_flip_flops, self.members)),
                    combiner=self.classes * self.sum_bits * self.summed)

    def evaluate(self, codes):
        """[rows, features] signed input codes -> ([rows, members, classes] codes, [rows, classes] sums)."""
        x = (np.asarray(codes)[:, list(self.used)] & (2 ** self.in_bits - 1)).astype(np.int64)
        out = np.stack([signed(look_up(m.layers, x), self.code_bits) for m in self.members], 1)
        return out, out.sum(1)

    def codes_after_reset(self):
        """Member codes in the `depth` cycles after a reset: every register holds zeros, stage by stage."""
        out = np.zeros((self.depth, len(self.members), self.classes), np.int64)
        for i, m in enumerate(self.members):
            for t in range(self.delay(m), self.depth):
                rest = m.layers[len(m.layers) - 1 - (t - self.delay(m)):]
                out[t, i] = signed(look_up(rest, np.zeros((1, rest[0].inputs.max() + 1), np.int64)), self.code_bits)[0]
        return out


def look_up(layers, s):
    """Send bit patterns through a list of table layers."""
    for l in layers:
        address = np.zeros((len(s), len(l.neurons)), np.int64)
        for j in range(l.inputs.shape[1]):
            address = address << l.in_bits | s[:, l.inputs[:, j]]
        s = l.tables[np.arange(len(l.neurons)), address]
    return s


def sum_width(bits, n):
    """Two's-complement bits for a sum of n signed `bits`-bit codes. The lowest sum, -n * 2**(bits-1), decides."""
    return bits + (n - 1).bit_length()


def signed(patterns, bits):
    return patterns - ((patterns >> (bits - 1)) << bits)


def _layer(kind, module, rows, inputs_from, in_quant, out_quant):
    """Tables `rows` of one library layer. Input numbers are relative to `inputs_from`."""
    in_bits, out_bits = (int(q.get_scale_factor_bits()[1]) for q in (in_quant, out_quant))
    for q, b in ((in_quant, in_bits), (out_quant, out_bits)):
        if len(q.get_bin_state_space()) != 2 ** b:
            raise ValueError('Only quantizers that use all of their codes can be exported')
    inputs, tables = [], []
    for r in rows:
        indices, states, _, outputs = module.neuron_truth_tables[r]
        states = states.long().cpu().numpy() & (2 ** in_bits - 1)
        address = np.zeros(len(states), np.int64)
        for j in range(states.shape[1]):
            address = address << in_bits | states[:, j]
        if not np.array_equal(np.sort(address), np.arange(2 ** (in_bits * states.shape[1]))):
            raise ValueError('A truth table does not cover every input exactly once')
        table = np.empty(len(address), np.int64)
        table[address] = outputs.long().cpu().numpy() & (2 ** out_bits - 1)
        inputs.append([int(i) - inputs_from for i in indices])
        tables.append(table)
    return Layer(kind, tuple(range(len(rows))), np.array(inputs), in_bits, out_bits, np.stack(tables), len(rows))


def _trim(layers):
    """Keep what the outputs can reach. Returns the layers and the features they read."""
    live, out = np.arange(len(layers[-1].neurons)), []
    for l in reversed(layers):
        inputs = l.inputs[live]
        below = np.unique(inputs)
        out.append(Layer(l.kind, tuple(int(i) for i in live), np.searchsorted(below, inputs), l.in_bits,
                         l.out_bits, l.tables[live], l.total))
        live = below
    return out[::-1], live


def build_circuit(model, positions=None, combiner='sum', winner=False, source=None):
    """The circuit of a trained ensemble that keeps only `positions`. `model` itself is not changed."""
    positions = member_ids(range(model.n_members) if positions is None else positions, model.n_members)
    if not get_combiner(combiner).sums_codes:
        raise ValueError(f'No circuit exists for combiner {combiner!r}. Only sum and mean, which share one, can be exported.')
    small = model.keep(positions).cpu().eval()
    hybrid = isinstance(small, HybridEnsemble)
    if hybrid and len(set(small.score_format())) != 1:
        raise ValueError('Member scores on different scales cannot be added as integers')
    with contextlib.redirect_stdout(io.StringIO()):   # the library prints shapes
        use_tables(small)
    n_in, n_out = small.specs[0]['input_length'], small.specs[0]['output_length']
    chains = []
    for i, net in enumerate(small.members):
        inner = [_layer('neurons', l, range(l.out_features), 0, l.input_quant, l.output_quant) for l in net.module_list]
        if hybrid:
            first, last = net.module_list[0].input_quant, net.module_list[-1].output_quant
            inner.insert(0, _layer('input_alignment', small.input_quant_layer, range(i * n_in, (i + 1) * n_in), 0,
                                   small.input_quant, first))
            inner.append(_layer('output_alignment', small.output_quant_layer, range(i * n_out, (i + 1) * n_out),
                                i * n_out, last, small.output_quant_layer.output_quant))
        chains.append(_trim(inner))
    used = np.unique(np.concatenate([features for _, features in chains]))
    members = []
    for p, (layers, features) in zip(positions, chains):
        first = layers[0]
        layers[0] = Layer(first.kind, first.neurons, np.searchsorted(used, features)[first.inputs], first.in_bits,
                          first.out_bits, first.tables, first.total)
        members.append(Member(p, model.specs[p]['architecture'], tuple(layers)))
    return Circuit(tuple(members), n_in, members[0].layers[0].in_bits, tuple(int(u) for u in used), n_out,
                   summed=hybrid, winner=winner, source=source or {})


def _first_layer(model):
    return model.input_quant_layer if isinstance(model, HybridEnsemble) else model.network.module_list[0]


@torch.no_grad()
def input_codes(model, x):
    """Integer codes that arrive at the circuit for real-valued features, from the model's own quantizer."""
    quant = _first_layer(model).input_quant
    scale, bits = quant.get_scale_factor_bits()
    codes = (quant(x) / scale).round().long().cpu().numpy()
    assert codes.min() >= -2 ** (int(bits) - 1) and codes.max() < 2 ** (int(bits) - 1)
    return codes


@torch.no_grad()
def network_codes(model, codes, batch=1024):
    """Member codes of the trained floating-point network for given input codes. No lookup tables involved."""
    from ..train import codes_of

    layer = _first_layer(model)
    scale = layer.input_quant.get_scale_factor_bits()[0]
    layer.apply_input_quant = False
    try:
        x = torch.as_tensor(np.asarray(codes)).float() * scale
        return torch.cat([codes_of(model.member_scores(b), model.score_format()) for b in x.split(batch)]).numpy()
    finally:
        layer.apply_input_quant = True


def report(circuit):
    """Cost of the exported circuit: LUTs by formula, flip-flops and latency from its structure."""
    luts = {}
    for m in circuit.members:
        for l in m.layers:
            luts[l.kind] = luts.get(l.kind, 0) + l.luts()
    fmt = [dict(scale=1., offset=0., bits=circuit.code_bits)] * len(circuit.members)
    luts['combiner'] = get_combiner('sum').luts(fmt, circuit.classes) if circuit.summed else 0
    ff = circuit.flip_flops()
    total, without = sum(ff.values()), 'choosing the winning class'
    if circuit.winner:   # an optional extra, so it stays out of the totals that are compared
        luts['winner (not in total)'] = None
        ff['winner (not in total)'] = (circuit.classes - 1).bit_length()
        without += ' (present in this RTL, listed as a part)'
    return HardwareReport(
        stage='estimated', scope='circuit', source='LUTCost and register count of the exported RTL (lutens.hardware.circuit)',
        luts=sum(v for v in luts.values() if v is not None), flip_flops=total, latency_cycles=circuit.latency,
        components=luts, component_flip_flops=ff,
        members=[dict(position=m.position, architecture=m.architecture, luts=sum(l.luts() for l in m.layers),
                      flip_flops=circuit.member_flip_flops(m)) for m in circuit.members],
        includes=['kept members', 'input and output alignment', 'pipeline registers', *(['class sums'] if circuit.summed else [])],
        excludes=['quantizing raw inputs', without],
        notes=['LUTs come from a formula, before any FPGA tool.',
               'Flip-flops are the register bits written in the RTL. A tool may merge, move or copy registers.'])


@backend('rtl')
def rtl(model, positions=None, combiner='sum'):
    """Like `estimate`, but from the circuit that `lutens export` writes, with flip-flops and latency."""
    return report(build_circuit(model, positions, combiner))
