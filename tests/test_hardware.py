import json
import tempfile
import unittest
from pathlib import Path

import torch

from helpers import BASELINES, ROOT, specs, synthetic, warmed
from lutens.device import setup
from lutens.hardware import HardwareReport
from lutens.hardware.estimate import estimate, lut_cost, member_costs, reachable
from lutens.hardware.vivado import read_reports
from lutens.models import LayerInfo, describe_layers
from lutens.models.ensemble import build

SYNTH = ROOT / 'reference/logicnets/archived/jscs_synth_test'


class Reports(unittest.TestCase):
    def test_unknown_is_not_zero(self):
        r = HardwareReport('estimated', 'component', 'x', luts=3)
        self.assertIsNone(r.dsps)
        with tempfile.TemporaryDirectory() as d:
            r.save(Path(d, 'r.json'))
            self.assertIsNone(json.loads(Path(d, 'r.json').read_text())['dsps'])
            self.assertEqual(HardwareReport.load(Path(d, 'r.json')), r)
        for bad in (dict(stage='guess'), dict(luts=-1), dict(luts=float('nan')), dict(stage='synthesized')):
            with self.assertRaises(ValueError):
                HardwareReport(**dict(dict(stage='estimated', scope='circuit', source='x'), **bad))

    def test_real_vivado_reports(self):
        r = read_reports(SYNTH / 'logicnet_0_utilization_placed.rpt', SYNTH / 'logicnet_0_timing_summary_routed.rpt', 5)
        self.assertEqual((r.stage, r.luts, r.flip_flops, r.dsps, r.brams), ('placed_and_routed', 244, 270, 0, 0))
        self.assertAlmostEqual(r.fmax_mhz, 1000 / .702)
        self.assertAlmostEqual(r.latency_ns, 5 * .702)
        r = read_reports(SYNTH / 'logicnet_0_utilization_synth.rpt')
        self.assertEqual((r.stage, r.luts, r.fmax_mhz, r.latency_ns), ('synthesized', 245, None, None))
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'x.rpt').write_text('nothing useful')
            with self.assertRaises(ValueError):
                read_reports(Path(d, 'x.rpt'))
            # A missing row stays unknown.
            text = (SYNTH / 'logicnet_0_utilization_placed.rpt').read_text().replace('| DSPs ', '| DSPx ')
            Path(d, 'y.rpt').write_text(text)
            self.assertIsNone(read_reports(Path(d, 'y.rpt'), SYNTH / 'logicnet_0_timing_summary_routed.rpt').dsps)


class Estimates(unittest.TestCase):
    def test_lut_cost(self):
        self.assertEqual([lut_cost(x, 2) for x in (3, 4, 5, 6)], [2, 2, 2, 2])
        self.assertAlmostEqual(lut_cost(7, 3), 9)
        self.assertAlmostEqual(lut_cost(8, 1), 5)

    def test_reachable(self):
        layers = [LayerInfo(torch.tensor([[0, 1], [1, 2], [3, 3]]), 2, 2), LayerInfo(torch.tensor([[0, 1]]), 2, 2)]
        self.assertEqual(reachable(layers), ([2, 1], [0, 1, 2]))

    def test_unreachable_neurons_do_not_affect_outputs(self):
        """Overwriting everything the estimator calls dead leaves the scores unchanged."""
        setup('cpu')
        x, _ = synthetic(200)
        for name in BASELINES:
            model = warmed(build(specs(name, 1), 4, 'single'))
            layers, before = describe_layers(model.network), model(x)
            live = list(range(5))
            for info, layer in reversed(list(zip(layers, model.network.module_list))):
                live_now, live = live, sorted(set(info.inputs[live].flatten().tolist()))
                dead = [i for i in range(len(info.inputs)) if i not in live_now]
                if dead:
                    bn = layer.output_quant.pre_transforms[0]
                    bn.bias.data[dead] += 100
            self.assertTrue(torch.equal(model(x), before), name)

    def test_against_a_real_circuit(self):
        """One LogicNet-S with a published checkpoint and a placed design. A sanity check, not a calibration."""
        setup('cpu')
        model = build(specs('s-logicnets', 1), 1, 'single')
        weights = torch.load(SYNTH / 'best_accuracy.pth', map_location='cpu')['model_dict']
        model.load_state_dict({f'network.{k}': v for k, v in weights.items()})
        self.assertAlmostEqual(estimate(model).luts, 248)
        self.assertLess(abs(estimate(model).luts / 244 - 1), .05)

    def test_ensemble_cost_is_not_a_sum_of_members(self):
        setup('cpu')
        for name in BASELINES:
            model = build(specs(name, 4), 1)
            whole, costs = estimate(model), member_costs(model)
            self.assertAlmostEqual(whole.luts, sum(costs) + whole.components['combiner'])
            self.assertGreater(whole.components['combiner'], 0)
            part = estimate(model, [1, 3])
            self.assertAlmostEqual(part.luts, estimate(model.keep([1, 3])).luts)


if __name__ == '__main__':
    unittest.main()
