import json
import unittest

import numpy as np
import torch

from helpers import ROOT
from lutens import data
from lutens.metrics import measure, tie_split_accuracy

try:
    data.dataset_path()
    HAVE_DATA = True
except FileNotFoundError:
    HAVE_DATA = False


class Roles(unittest.TestCase):
    def test_v1_equals_committed_study_manifest(self):
        old = json.loads((ROOT / 'evidence/jsc-cernbox-v1.json').read_text())
        new = data.manifest('jsc-cernbox-v1')
        self.assertEqual(old['sha256'], new['sha256'])
        self.assertEqual({**old['splits'], **old['reserved']},
                         {k: dict(n=v['n'], sha256=v['sha256']) for k, v in new['roles'].items()})

    def test_v2_only_splits_pruning(self):
        v1, v2 = data._all_roles('jsc-cernbox-v1'), data._all_roles('jsc-cernbox-v2')
        for k in ('train', 'checkpoint', 'explore', 'reserve', 'final_test'):
            np.testing.assert_array_equal(v1[k], v2[k])
        np.testing.assert_array_equal(np.concatenate([v2['select'], v2['combine']]), v1['pruning'])
        self.assertEqual((len(v2['select']), len(v2['combine'])), (16384, 16384))
        everything = np.concatenate(list(v2.values()))
        self.assertEqual(len(np.unique(everything)), data.ROWS)
        self.assertEqual(len(everything), data.ROWS)

    def test_smoke_rows_are_training_rows(self):
        train = data.roles('jsc-cernbox-v2')['train']
        small = data.roles('jsc-cernbox-v2', smoke=True)
        rows = np.concatenate(list(small.values()))
        self.assertEqual((len(rows), len(np.unique(rows))), (5120, 5120))
        self.assertTrue(np.isin(rows, train).all())

    def test_held_out_rows_are_refused(self):
        self.assertFalse(set(data.HELD_OUT) & set(data.roles('jsc-cernbox-v2')))
        for name in data.HELD_OUT:
            with self.assertRaises(data.HeldOutError):
                data.load('jsc-cernbox-v2', [name])
            # The check comes before the file is opened, so a missing path is never reached.
            with self.assertRaises(data.HeldOutError):
                data.read_rows('/nonexistent', data._all_roles('jsc-cernbox-v2')[name][:1])

    @unittest.skipUnless(HAVE_DATA, 'needs the CERNBox file')
    def test_load(self):
        d = data.load('jsc-cernbox-v2', ['select', 'train'], smoke=True)
        self.assertEqual(set(d), {'select', 'train'})
        self.assertLess(d['train'].x.mean(0).abs().max(), 1e-4)
        self.assertEqual(d['select'].x.shape, (512, 16))
        x, y = data.read_rows(data.dataset_path(), d['select'].rows[::-1].copy())
        np.testing.assert_array_equal(y[::-1], d['select'].y.numpy())


class Metrics(unittest.TestCase):
    def test_ties(self):
        s = torch.tensor([[1., 1, 0], [2, 1, 0], [0, 0, 0]])
        self.assertAlmostEqual(tie_split_accuracy(s, torch.tensor([1, 0, 2])).item(), (.5 + 1 + 1 / 3) / 3)
        m = measure(s, torch.tensor([1, 0, 2]))
        self.assertEqual((m['ties'], m['correct']), (2, 1))


if __name__ == '__main__':
    unittest.main()
