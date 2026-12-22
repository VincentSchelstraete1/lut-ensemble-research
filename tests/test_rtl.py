"""Exported Verilog against the trained networks, in simulation. Needs Verilator (skipped without it)."""
import json
import re
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from helpers import BASELINES, ROOT, specs, synthetic, warmed
from lutens.device import setup
from lutens.hardware import circuit as circuit_module
from lutens.hardware.circuit import (Circuit, Layer, Member, build_circuit, input_codes, network_codes, report,
                                     sum_width)
from lutens.hardware.estimate import estimate
from lutens.hardware.simulate import check, corner_and_random_codes
from lutens.hardware.verilog import verilog
from lutens.models.ensemble import build
from lutens.train import codes_of
from test_pipeline import Workspace, cli

SIMULATOR = unittest.skipUnless(shutil.which('verilator'), 'needs Verilator')
ARCHIVED = {   # trained weights published by the authors: file, baseline, layout
    'LogicNet-S': ('logicnets/archived/jscs_synth_test', 's-logicnets', 'single'),
    'LogicNet-S hybrid': ('logicnets/archived/input_quants/small_inpq_6_2_ensemble_size1_seed1', 's-logicnets', 'hybrid'),
    'PolyLUT-XXS': ('polylut/archived/single_model_results/jsc_xxs', 'xxs-polylut', 'single'),
    'PolyLUT-XS': ('polylut/archived/single_model_results/jsc_xs', 'xs-polylut', 'single'),
}


def archived_model(name):
    folder, baseline, layout = ARCHIVED[name]
    model = build(specs(baseline, 1), 1, layout)
    weights = torch.load(ROOT / 'reference' / folder / 'best_accuracy.pth', map_location='cpu')['model_dict']
    model.load_state_dict({f'network.{k}': v for k, v in weights.items()} if layout == 'single' else weights)
    return model.eval()


def verify(test, model, positions=None, rows=1500, **options):
    """Full comparison, driven by codes and by raw features that go through the network's own quantizer."""
    c = build_circuit(model, positions, **options)
    small = model.keep([m.position for m in c.members])
    x = torch.cat([synthetic(rows, 8)[0], torch.full((1, 16), 1e6), torch.full((1, 16), -1e6)])   # the last two saturate
    codes = np.concatenate([corner_and_random_codes(c, rows), input_codes(model, x)])
    expected = network_codes(small, codes)
    direct = codes_of(small.member_scores(x).detach(), small.score_format()).numpy()
    test.assertTrue(np.array_equal(direct, expected[-len(x):]))
    return c, check(c, codes, expected)


def pass_through(k, bits, classes=5):
    """A hand-made circuit whose member codes equal its inputs, so any sum can be forced."""
    identity = np.tile(np.arange(2 ** bits), (classes, 1))
    members = tuple(Member(i, 'test', (Layer('neurons', tuple(range(classes)),
                                             np.arange(i * classes, (i + 1) * classes)[:, None], bits, bits, identity,
                                             classes),)) for i in range(k))
    return Circuit(members, k * classes, bits, tuple(range(k * classes)), classes, summed=True, winner=True)


class RtlStructure(unittest.TestCase):
    """What needs no simulator."""

    @classmethod
    def setUpClass(cls):
        setup('cpu')

    def test_registers_match_a_real_circuit(self):
        """The archived Vivado report of LogicNet-S lists 270 flip-flops and 244 LUTs."""
        r = report(build_circuit(archived_model('LogicNet-S')))
        self.assertEqual((r.flip_flops, r.latency_cycles), (270, 5))
        self.assertAlmostEqual(r.luts, 248)

    def test_costs(self):
        for names, keep in ((['xs-neuralut'] * 4, [0, 1, 3]), (['s-logicnets', 'xxs-polylut'], [0, 1])):
            model = build([specs(n, 1)[0] for n in names], 1)
            c = build_circuit(model, keep)
            r, e = report(c), estimate(model, keep)
            self.assertAlmostEqual(r.luts, e.luts)   # two independent ways to count reachable logic
            text = verilog(c)
            declared = sum(int(w) + 1 for w in re.findall(r'^  reg \[(\d+):0\] \w+;$', text, re.M))
            written = 0
            for m in re.split(r'\n(?=module )', text):   # tables use reg for combinational logic
                if 'posedge' in m:
                    written += sum(int(w) + 1 for w in re.findall(r'^  reg \[(\d+):0\] \w+;$', m, re.M))
            self.assertEqual(written, declared)
            self.assertEqual(written, r.flip_flops)

    def test_circuit_and_parts_stay_apart(self):
        model = build(specs('xs-neuralut', 3), 1)
        plain, extra = (report(build_circuit(model, winner=w)) for w in (False, True))
        # The optional winner logic never changes the numbers that are compared.
        self.assertEqual((plain.luts, plain.flip_flops, plain.latency_cycles),
                         (extra.luts, extra.flip_flops, extra.latency_cycles))
        self.assertIsNone(extra.components['winner (not in total)'])
        self.assertLess(sum(m['luts'] for m in plain.members), plain.luts)
        self.assertLess(sum(m['flip_flops'] for m in plain.members), plain.flip_flops)
        text = extra.text()
        self.assertLess(text.index('COMPLETE CIRCUIT'), text.index('PARTS'))
        self.assertIn('not checked', text)
        self.assertIsNone(plain.dsps)
        self.assertIsNone(plain.fmax_mhz)

    def test_refusals(self):
        with self.assertRaises(ValueError):
            build_circuit(build(specs('xs-neuralut', 2), 1), [0, 2])
        with mock.patch.dict('lutens.combine.COMBINERS'):
            from lutens.combine import Combiner, register
            register(Combiner('weights', lambda s, p, m: s.sum(1)))
            with self.assertRaisesRegex(ValueError, 'No circuit exists'):
                build_circuit(build(specs('xs-neuralut', 2), 1), combiner='weights')

    def test_sum_width_is_exact(self):
        for bits in range(1, 6):
            for n in range(1, 70):
                w, low = sum_width(bits, n), -n * 2 ** (bits - 1)
                self.assertTrue(-2 ** (w - 1) <= low and n * (2 ** (bits - 1) - 1) < 2 ** (w - 1))
                self.assertLess(low, -2 ** (w - 2) if w > 1 else 0, (bits, n))   # one bit less would overflow


@SIMULATOR
class RtlTrained(unittest.TestCase):
    def test_archived_checkpoints(self):
        setup('cpu')
        for name in ARCHIVED:
            with self.subTest(name=name):
                _, r = verify(self, archived_model(name), winner=True)
                self.assertGreater(r['distinct_codes'], 2)


class Baselines:
    """Briefly trained ensembles: full and pruned. Two classes, so that they run in parallel."""

    def check_baselines(self, names):
        setup('cpu')
        for name in names:
            model = warmed(build(specs(name, 3), 5))
            for keep in ([0, 1, 2], [1]):
                with self.subTest(name=name, keep=keep):
                    c, _ = verify(self, model, keep)
                    self.assertEqual([m.position for m in c.members], keep)


@SIMULATOR
class RtlSmallBaselines(Baselines, unittest.TestCase):
    def test_baselines(self):
        self.check_baselines([n for n in BASELINES if n != 'xs-polylut'])


@SIMULATOR
class RtlLargeBaseline(Baselines, unittest.TestCase):
    def test_baselines(self):
        self.check_baselines(['xs-polylut'])


@SIMULATOR
class RtlPruned(unittest.TestCase):
    def test_odd_sizes(self):
        setup('cpu')
        model = warmed(build(specs('xs-neuralut', 9), 6))
        for keep in ([0, 1, 2, 3, 4, 5, 6, 7, 8], [0, 2, 3, 5, 8], [0, 1, 2, 4, 5, 6, 7]):
            with self.subTest(keep=keep):
                verify(self, model, keep, winner=True)


@SIMULATOR
class RtlMixed(unittest.TestCase):
    def test_mixed_architectures(self):
        """Members with 2 and 5 layers and different code widths, so their pipelines must be aligned."""
        setup('cpu')
        model = warmed(build([specs(n, 1)[0] for n in ('xs-neuralut', 's-logicnets', 'xxs-polylut', 'xs-neuralut')], 7))
        for keep in ([0, 1, 2, 3], [0, 1, 3], [0, 2, 3]):
            with self.subTest(keep=keep):
                c, r = verify(self, model, keep, winner=True)
                deep = 1 in keep
                self.assertEqual([c.delay(m) for m in c.members], [0 if m.position == 1 else 3 * deep for m in c.members])
                self.assertEqual(r['latency_cycles'], 8 if deep else 5)


@SIMULATOR
class RtlArithmetic(unittest.TestCase):
    """Signed sums at their limits, for 2- to 4-bit codes and up to 33 members."""

    def codes(self, k, bits):
        lo, hi = -2 ** (bits - 1), 2 ** (bits - 1) - 1
        rng = np.random.default_rng(k)
        extremes = [np.full((1, k * 5), lo), np.full((1, k * 5), hi), rng.choice([lo, hi], (300, k * 5))]
        one_class = np.where(np.arange(k * 5) % 5 == np.arange(5)[:, None], lo, hi)
        return np.concatenate([*extremes, one_class, rng.integers(lo, hi + 1, (1000, k * 5))])

    def run_case(self, case):
        k, bits = case
        x = self.codes(k, bits)
        r = check(pass_through(k, bits), x, x.reshape(-1, k, 5), jobs=1)
        return case, (r['smallest_sum'], r['largest_sum'])

    def test_extreme_sums(self):
        cases = [(k, 2) for k in (1, 2, 3, 5, 7, 8, 9, 16, 17, 33)] + [(3, 3), (5, 3), (3, 4), (16, 4)]
        with ThreadPoolExecutor(3) as pool:
            for (k, bits), limits in pool.map(self.run_case, cases):
                self.assertEqual(limits, (-k * 2 ** (bits - 1), k * (2 ** (bits - 1) - 1)), (k, bits))

    def test_table_entries_that_no_input_reaches(self):
        """Every address of every table is driven, so an error cannot hide behind the chosen inputs."""
        c, x = pass_through(3, 4), np.random.default_rng(1).integers(-3, 4, (200, 15))   # never uses code 7
        text = verilog(c)
        bad = text.replace("4'd7: r = 4'd7;", "4'd7: r = 4'd6;", 1)
        self.assertNotEqual(text, bad)
        check(c, x, x.reshape(-1, 3, 5), text)
        with self.assertRaisesRegex(ValueError, 'table differs'):
            check(c, x, x.reshape(-1, 3, 5), bad)

    def test_overflow_in_the_rtl_is_caught(self):
        """An adder that is one bit too narrow wraps around, and only extreme sums show it."""
        c, x = pass_through(5, 2), self.codes(5, 2)
        w = c.sum_bits
        good = verilog(c)
        bad = good.replace('{sum4, sum3, sum2, sum1, sum0}',
                           '{' + ', '.join(f'sum{j}[{w - 2}], sum{j}[{w - 2}:0]' for j in reversed(range(5))) + '}')
        self.assertNotEqual(good, bad)
        with self.assertRaisesRegex(ValueError, 'class sums'):
            check(c, x, x.reshape(-1, 5, 5), bad)
        calm = np.clip(x, -1, 1)   # sums of small codes never reach the missing bit
        check(c, calm, calm.reshape(-1, 5, 5), bad)

    def test_too_narrow_sum_is_caught(self):
        x = self.codes(4, 2)
        with mock.patch.object(circuit_module, 'sum_width', lambda bits, n: sum_width(bits, n) - 1):
            with self.assertRaisesRegex(ValueError, 'width is too small'):
                check(pass_through(4, 2), x, x.reshape(-1, 4, 5))


@SIMULATOR
class RtlBugs(unittest.TestCase):
    """Each deliberate mistake in the Verilog must be caught. Otherwise a pass would mean little."""

    @classmethod
    def setUpClass(cls):
        setup('cpu')
        model = warmed(build([specs(n, 1)[0] for n in ('xs-neuralut', 's-logicnets', 'xs-neuralut')], 7))
        cls.c = build_circuit(model, winner=True)
        cls.x = corner_and_random_codes(cls.c, 3000)
        cls.expected = network_codes(model, cls.x)
        cls.text = verilog(cls.c)

    def swap(self, pattern, change, module=''):
        """Edit the first match of `pattern` inside one module."""
        start = self.text.index(f'\nmodule {module}') if module else 0
        m = re.compile(pattern, re.M).search(self.text, start)
        self.assertIsNotNone(m, pattern)
        new = change(m)
        self.assertNotEqual(new, m.group(0))
        return self.text[:m.start()] + new + self.text[m.end():]

    def test_bugs(self):
        first = self.c.members[0].layers[1]
        bugs = {
            'inputs of one neuron swapped': self.swap(
                r'member_0_1_%d n\S+ \(\.a\({(\S+), (\S+), ' % first.neurons[0],
                lambda m: m.group(0).replace(m.group(1), '#').replace(m.group(2), m.group(1)).replace('#', m.group(2)),
                'member_0 '),
            'one table entry': self.swap(r"6'd17: r = 2'd(\d);", lambda m: f"6'd17: r = 2'd{(int(m.group(1)) + 1) % 4};"),
            'unsigned member codes': self.text.replace('{2{codes[', "{2{1'b0 & codes["),
            'a member missing from a sum': self.swap(r'\+ m2_c3\)', lambda m: '+ 4\'d0)', 'combiner'),
            'two classes swapped': self.swap(r'\{sum4, sum3, sum2, sum1, sum0\}', lambda m: '{sum4, sum3, sum2, sum0, sum1}'),
            'two features swapped': self.swap(r'\{(x\[\d+:\d+\]), (x\[\d+:\d+\])', lambda m: f'{{{m.group(2)}, {m.group(1)}'),
            'a missing pipeline register': self.swap(
                r"always @\(posedge clk\) delay0 <= rst \? \d+'d0 : (\w+);", lambda m: f'always @* delay0 = {m.group(1)};'),
            'an extra pipeline register': self.swap(
                r'  assign sums = r;', lambda m: '  reg [19:0] q;\n  always @(posedge clk) q <= r;\n  assign sums = q;', 'combiner'),
            'a register without reset': self.swap(r"r1 <= rst \? \d+'d0 : s1", lambda m: 'r1 <= s1', 'member_1 '),
            'reset with the wrong polarity': self.swap(r'r <= rst \?', lambda m: 'r <= !rst ?', 'combiner'),
            'ties go to the last class': self.swap(r'.*winner \(input.*(?:\n.*)*?endmodule', lambda m: m.group(0).replace(' > ', ' >= ')),
            'winner compares unsigned': self.swap(r'.*winner \(input.*(?:\n.*)*?endmodule', lambda m: m.group(0).replace(' signed', '')),
        }

        # What must notice each bug. Anything else, such as a syntax error, would prove nothing.
        reasons = dict.fromkeys(bugs, 'member codes')
        reasons.update({'unsigned member codes': 'class sums', 'a member missing from a sum': 'class sums',
                        'two classes swapped': 'class sums', 'an extra pipeline register': 'class sums',
                        'a register without reset': 'Reset does not clear every', 'one table entry': '',
                        'reset with the wrong polarity': 'class sums', 'ties go to the last class': 'winning class',
                        'winner compares unsigned': 'winning class'})

        def attempt(item):
            try:
                check(self.c, self.x, self.expected, item[1], jobs=1)
            except ValueError as e:
                return item[0], str(e)
            return item[0], None

        with ThreadPoolExecutor(4) as pool:
            self.assertIsNone(attempt(('correct', self.text))[1])
            for name, error in pool.map(attempt, bugs.items()):
                print(f'{name}: {error}')
                with self.subTest(bug=name):
                    self.assertIsNotNone(error, 'not caught')
                    self.assertIn(reasons[name], error)


@SIMULATOR
class RtlCommands(Workspace):
    def test_export_and_simulate(self):
        run = self.train('xs-neuralut', 'run')
        before = {p.name: p.read_bytes() for p in run.iterdir()}
        out = self.dir / 'rtl'
        cli('export', run, '--keep-members', 0, 1, 3, '--out', out)
        load = lambda name: json.loads((out / name).read_text())
        self.assertFalse(load('cost.json')['functionally_verified'])
        self.assertIn('OK', cli('simulate', out))
        v = load('verification.json')
        self.assertTrue(v['functionally_verified'] and load('cost.json')['functionally_verified'])
        self.assertEqual(v['inputs']['real_checkpoint_rows'], 1024)
        self.assertEqual(load('circuit.json')['kept_members'], [0, 1, 3])
        self.assertTrue(load('circuit.json')['smoke'])
        with self.assertRaises(FileExistsError):
            cli('export', run, '--out', out)
        # A changed design loses its verified mark.
        text = (out / 'circuit.v').read_text()
        (out / 'circuit.v').write_text(text.replace("6'd3: r = 2'd", "6'd3: r = 2'd0 | 2'd", 1))
        with self.assertRaisesRegex(ValueError, 'changed after the export'):
            cli('simulate', out)
        self.assertFalse(load('verification.json')['functionally_verified'] or load('cost.json')['functionally_verified'])
        self.assertEqual(before, {p.name: p.read_bytes() for p in run.iterdir()})   # the run itself is untouched
        self.assertIn('COMPLETE CIRCUIT', cli('cost', run, '--backend', 'rtl', '--text'))


if __name__ == '__main__':
    unittest.main()
