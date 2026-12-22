"""`lutens export` and `lutens simulate`: a directory with the Verilog of one trained, possibly pruned ensemble.

  circuit.v           the design
  circuit.json        checkpoint, kept members, ports, latency, and the hash of circuit.v
  cost.json           estimated cost of the complete circuit, with its parts listed apart
  verification.json   written by `lutens simulate`: what was compared, or why it failed

`lutens vivado` (job.py) turns such a directory into a folder for a machine with Vivado.
"""
import dataclasses
import hashlib
import json
from pathlib import Path

import numpy as np

from ..data import SHA256, dataset_path, load
from ..device import provenance
from ..runs import open_run
from ..train import dump
from .circuit import build_circuit, input_codes, network_codes, report
from .simulate import check, corner_and_random_codes, version
from .verilog import verilog


def _hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def describe(circuit, text):
    c = circuit
    return dict(
        circuit_sha256=_hash(text), top='ensemble', latency_cycles=c.latency, inputs_per_cycle=1,
        input=dict(features=c.features, bits=c.in_bits, encoding='twos-complement codes of the input quantizer, feature 0 lowest',
                   features_read=list(c.used)),
        output=dict(classes=c.classes, bits=c.sum_bits, encoding='twos-complement class sums, class 0 lowest',
                    winner_port=c.winner),
        members=[dict(position=m.position, architecture=m.architecture, delay_registers=c.delay(m),
                      layers=[dict(kind=l.kind, tables=len(l.neurons), tables_before_trimming=l.total,
                                   address_bits=l.address_bits, output_bits=l.out_bits) for l in m.layers])
                 for m in c.members])


def export(path, out, positions=None, combiner='sum', winner=False):
    """Write the circuit of a finished run into the new directory `out`. The run is only read."""
    run, out = open_run(path), Path(out)
    circuit = build_circuit(run.model(), positions, combiner, winner)
    text = verilog(circuit)
    archived = dict(archived=True) if run.archived else {}
    out.mkdir(parents=True, exist_ok=False)
    (out / 'circuit.v').write_text(text)
    dump(out / 'circuit.json', dict(
        kind='lutens-circuit', run=dict(path=str(run.path.resolve()), sha256=run.checkpoint_sha256, label=run.label, **archived),
        smoke=run.config['smoke'], trained_members=len(run.config['specs']),
        kept_members=[m.position for m in circuit.members], combiner=combiner, **describe(circuit, text),
        **provenance('cpu')))
    cost = report(circuit)
    cost.files = {'circuit.v': _hash(text)}
    cost.save(out / 'cost.json')
    return circuit


def simulate(out, random_rows=4096, data_rows=4096, data_path=None):
    """Compare an exported directory with its checkpoint and record the outcome.

    Real inputs are rows of the `checkpoint` role, which training has already used. No labels are read
    here, and nothing is chosen from the result. Without the dataset only generated inputs are used.
    """
    out = Path(out)
    m = json.loads((out / 'circuit.json').read_text())
    text = (out / 'circuit.v').read_text()
    run = open_run(m['run']['path'])
    record = dict(kind='lutens-verification', circuit_sha256=_hash(text), checkpoint_sha256=run.checkpoint_sha256,
                  simulator=version(), functionally_verified=False,
                  meaning='Clock-cycle simulation against the trained network. Not synthesis, clock speed or power.')
    try:
        if run.checkpoint_sha256 != m['run']['sha256']:
            raise ValueError('The checkpoint changed after the export')
        model = run.model()
        circuit = build_circuit(model, m['kept_members'], m['combiner'], m['output']['winner_port'])
        if json.loads(json.dumps(describe(circuit, text))) != {k: m[k] for k in describe(circuit, text)}:
            raise ValueError('circuit.v or circuit.json changed after the export')
        parts = dict(generated=corner_and_random_codes(circuit, random_rows))
        real = None
        try:
            dataset_path(data_path)
            have_data = data_rows and run.dataset_sha256 == SHA256
        except FileNotFoundError:
            have_data = False
        if have_data:
            c = run.config
            real = load(c['protocol'], ['checkpoint'], c['smoke'], data_path)['checkpoint'].x[:data_rows]
            parts['real_checkpoint_rows'] = input_codes(model, real)
        small = model.keep(m['kept_members'])
        codes = np.concatenate(list(parts.values()))
        expected = network_codes(small, codes)
        if real is not None:   # from raw features through the network's own quantizer
            from ..train import codes_of
            direct = codes_of(small.member_scores(real).detach(), small.score_format()).numpy()
            if not np.array_equal(direct, expected[-len(real):]):
                raise ValueError('Quantized inputs do not reproduce the network on real rows')
        record.update(checked=check(circuit, codes, expected, text), inputs={k: len(v) for k, v in parts.items()},
                      functionally_verified=True)
    except ValueError as error:
        record['error'] = str(error)
        raise
    finally:
        record.update(provenance('cpu'))
        dump(out / 'verification.json', record)
        cost = report(circuit) if record['functionally_verified'] else None
        if cost:
            dataclasses.replace(cost, functionally_verified=True, files={'circuit.v': _hash(text)}).save(out / 'cost.json')
        elif (out / 'cost.json').exists():
            old = json.loads((out / 'cost.json').read_text())
            dump(out / 'cost.json', dict(old, functionally_verified=False))
    return record
