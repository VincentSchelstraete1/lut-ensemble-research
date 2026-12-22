"""Run every Python example of docs/DEVELOPER_GUIDE.md the way a real file would be loaded."""
import contextlib
import io
import os
import re
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from helpers import BASELINES, ROOT, specs, synthetic, warmed
from lutens.cli import main
from lutens.combine import COMBINERS, combiner
from lutens.data import dataset_path
from lutens.device import setup
from lutens.hardware import BACKENDS
from lutens.hardware.estimate import estimate
from lutens.models import ARCHITECTURES
from lutens.models.ensemble import build
from lutens.models.tables import use_tables
from lutens.select import SELECTORS, Problem, choose
from lutens.train import codes_of
from test_scores import fake

BLOCKS = re.findall(r'```python\n(.*?)```', (ROOT / 'docs/DEVELOPER_GUIDE.md').read_text(), re.S)


def example(name):
    code = next(b for b in BLOCKS if name in b.splitlines()[0])
    package = re.search(r'src/(lutens/\w+)/', code).group(1).replace('/', '.')
    scope = dict(__name__=f'{package}.{name}', __package__=package)
    exec(compile(code, name, 'exec'), scope)
    return scope


class Guide(unittest.TestCase):
    def setUp(self):
        setup('cpu')
        for registry in (SELECTORS, COMBINERS, ARCHITECTURES, BACKENDS):
            patch = mock.patch.dict(registry)
            patch.start()
            self.addCleanup(patch.stop)

    def test_selector(self):
        example('least_redundant')
        s = fake(5)
        scores = s.scores.clone()
        scores[:, 4] = scores[:, 2]   # a duplicate member
        kept = choose('least_redundant', Problem(scores, s.codes, s.labels, s.members), 4)
        self.assertFalse({2, 4} <= set(kept))

    def test_combiner(self):
        example('accuracy_weighted')
        s, c = fake(), combiner('accuracy_weighted')
        params = c.fit(s.scores, s.labels, s.members)
        self.assertEqual(len(params['weights']), 6)
        self.assertEqual(c.combine(s.scores, params, s.members).shape, (400, 5))
        self.assertIsNone(c.luts(s.members, 5))

    def test_architecture(self):
        example('tanhlinear')
        spec = dict(specs('xs-neuralut', 1)[0], architecture='tanhlinear', gain=2.0)
        model = warmed(build([spec] * 2 + specs('xxs-polylut', 1), 3))
        x, _ = synthetic(200)
        s = model.member_scores(x)
        self.assertTrue(torch.equal(model.keep([1, 2]).member_scores(x), s[:, [1, 2]]))
        self.assertGreater(estimate(model).luts, 0)
        codes = codes_of(s, model.score_format())
        self.assertTrue(torch.equal(use_tables(model).member_scores(x).int(), codes))

    def test_backend(self):
        example('finished_build')
        src = ROOT / 'reference/logicnets/archived/jscs_synth_test'
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, LUTENS_BUILD=d):
            shutil.copy(src / 'logicnet_0_utilization_placed.rpt', Path(d, 'utilization_placed.rpt'))
            shutil.copy(src / 'logicnet_0_timing_summary_routed.rpt', Path(d, 'timing_routed.rpt'))
            r = BACKENDS['finished_build'](None, None, 'sum')
        self.assertEqual((r.stage, r.luts), ('placed_and_routed', 244))

    def test_fine_tuning(self):
        try:
            dataset_path()
        except FileNotFoundError:
            self.skipTest('needs the CERNBox file')
        scope = {}
        exec(next(b for b in BLOCKS if 'def fine_tune' in b), scope)
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            main(['train', '--device', 'cpu', '--config', str(BASELINES['xxs-polylut']), '--members', '3',
                  '--seed', '1', '--smoke', '--epochs', '2', '--out', f'{d}/run'])
            small = scope['fine_tune'](f'{d}/run', [0, 2], 2, Path(d, 'tuned'), smoke=True)
            self.assertEqual(small.n_members, 2)
            self.assertTrue(Path(d, 'tuned/best.pt').exists())


if __name__ == '__main__':
    unittest.main()
