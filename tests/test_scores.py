"""Score files, pools, physical pruning, selection and combining on synthetic data."""
import copy
import dataclasses
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from helpers import BASELINES, ROOT, specs, synthetic, warmed
from lutens import scores as S
from lutens.combine import COMBINERS, combiner
from lutens.data import CLASSES, row_hash
from lutens.device import setup
from lutens.models.ensemble import build
from lutens.select import Problem, choose, selector
from lutens.train import codes_of


def fake(members=6, rows=400, seed=0, scale=.5, sha='a' * 64, offset=0., architecture='neuralut', **meta):
    g = torch.Generator().manual_seed(seed)
    labels = torch.randint(0, 5, (rows,), generator=torch.Generator().manual_seed(99))
    codes = torch.randint(-2, 2, (rows, members, 5), generator=g)
    quality = torch.linspace(0, .6, members)
    good = torch.rand(rows, members, generator=g) < quality
    codes[good] = torch.where(torch.nn.functional.one_hot(labels, 5).bool()[:, None].expand(-1, members, -1), 1, -1)[good]
    codes = codes.to(torch.int32)
    ids = np.arange(rows)
    info = [dict(id=f'{sha[:12]}:{i}', checkpoint_sha256=sha, index=i, architecture=architecture, model='m', seed=1,
                 layout='hybrid', scale=scale, offset=offset, bits=2) for i in range(members)]
    base = dict(format=S.FORMAT, protocol='p', smoke=True, role='select', rows=row_hash(ids), dataset_sha256='d',
                classes=list(CLASSES), training_rows={}, representation='r')
    return S.MemberScores((codes * scale + offset).float(), codes, labels, ids, info, dict(base, **meta)).check()


class Files(unittest.TestCase):
    def test_round_trip_and_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            s, path = fake(), Path(d, 's.npz')
            s.save(path)
            self.assertEqual(S.MemberScores.load(path).digest(), s.digest())
            with self.assertRaises(FileExistsError):
                s.save(path)
            with np.load(path) as f:
                content = dict(f)
            content['labels'] = content['labels'][::-1]
            np.savez(Path(d, 'bad.npz'), **content)
            with self.assertRaisesRegex(ValueError, 'corrupt'):
                S.MemberScores.load(Path(d, 'bad.npz'))

    def test_pool_accepts_only_compatible_files(self):
        a, b = fake(3), fake(2, seed=1, scale=.7, sha='b' * 64, offset=.1, architecture='polylut')
        p = S.pool([a, b])
        self.assertEqual((len(p.members), p.scores.shape[1]), (5, 5))
        self.assertTrue(torch.equal(p.subset([3, 4]).scores, b.scores))
        self.assertEqual(p.positions([b.ids[1], a.ids[0]]), [0, 4])
        for bad in (dict(classes=list(CLASSES[::-1])), dict(role='explore'), dict(dataset_sha256='other'),
                    dict(training_rows=dict(x=1)), dict(representation='logits'), dict(protocol='q'), dict(smoke=False)):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, list(bad)[0]):
                S.pool([a, fake(2, sha='b' * 64, **bad)])
        with self.assertRaisesRegex(ValueError, 'twice'):
            S.pool([a, a])
        other_rows = dataclasses.replace(b, rows=b.rows[::-1].copy(), meta=dict(b.meta, rows=row_hash(b.rows[::-1])))
        with self.assertRaisesRegex(ValueError, 'rows'):
            S.pool([a, other_rows])
        relabelled = dataclasses.replace(b, labels=b.labels.flip(0))
        with self.assertRaisesRegex(ValueError, 'labels'):
            S.pool([a, relabelled])

    def test_check_rejects_bad_content(self):
        s = fake()
        for change in (dict(scores=s.scores * 1.01), dict(rows=s.rows + 1), dict(members=s.members[:-1]),
                       dict(codes=s.codes + 1)):
            with self.subTest(change=list(change)), self.assertRaises(ValueError):
                dataclasses.replace(s, **change).check()
        wide = [dict(m, bits=1) for m in s.members]
        with self.assertRaisesRegex(ValueError, 'bits'):
            dataclasses.replace(s, members=wide).check()


class PhysicalPruning(unittest.TestCase):
    def test_keep_equals_cached_subset(self):
        setup('cpu')
        x, _ = synthetic(300)
        for name in BASELINES:
            model = warmed(build(specs(name, 4), 3))
            before = copy.deepcopy(model.state_dict())
            rng = torch.get_rng_state()
            all_scores = model.member_scores(x)
            self.assertFalse(torch.equal(all_scores[:, 0], all_scores[:, 1]))
            for ids in ([0], [1, 3], [2, 0, 1]):
                small = model.keep(ids)
                self.assertTrue(torch.equal(small.member_scores(x), all_scores[:, sorted(ids)]), (name, ids))
                self.assertTrue(torch.equal(small(x), all_scores[:, sorted(ids)].sum(1)))
            self.assertTrue(torch.equal(rng, torch.get_rng_state()))
            self.assertTrue(all(torch.equal(v, before[k]) for k, v in model.state_dict().items()))
            for bad in ([], [0, 0], [4], [True]):
                with self.assertRaises(ValueError):
                    model.keep(bad)

    def test_mixed_architectures_in_one_shell(self):
        setup('cpu')
        x, y = synthetic(300)
        mixed = [specs(n, 1)[0] for n in ('xs-neuralut', 's-logicnets', 'xxs-polylut')]
        model = build(mixed, 1)
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        self.assertTrue(all(any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())
                            for m in model.members))
        s = warmed(model).member_scores(x)
        self.assertTrue(torch.equal(model.keep([1, 2]).member_scores(x), s[:, [1, 2]]))
        with self.assertRaisesRegex(ValueError, 'agree'):
            build([mixed[0], specs('xs-polylut', 1)[0]], 1)   # 2-bit and 3-bit common outputs

    def test_single_layout_scores_have_scale_and_offset(self):
        setup('cpu')
        x, _ = synthetic(300)
        model = warmed(build(specs('xxs-polylut', 1), 2, 'single'))
        s, fmt = model.member_scores(x), model.score_format()
        self.assertNotEqual(fmt[0][1], 0)
        codes = codes_of(s, fmt)
        self.assertTrue(-2 <= codes.min() and codes.max() <= 1)
        torch.testing.assert_close(codes * fmt[0][0] + fmt[0][1], s)


class Selection(unittest.TestCase):
    def problem(self, **kw):
        s = fake(**kw)
        return Problem(s.scores, s.codes, s.labels, s.members)

    def test_controls_equal_study_code(self):
        sys.path[:0] = [str(ROOT / 'examples/jet_substructure')]
        from members import selections
        for n, k in ((4, 2), (8, 3)):
            for seed in range(3):
                p = self.problem(members=n, seed=seed)
                old = selections(p.scores, p.labels, 'sum', range(4), k)
                for size in range(1, n + 1):
                    for name in ('accuracy', 'greedy', *(f'random:seed={i}' for i in range(4))):
                        self.assertEqual(choose(name, p, size), old[name.replace(':seed=', '-')][size - 1], name)
                best = min((s for s in old['exhaustive'] if len(s) == k), key=lambda s: (p.loss(s), s))
                self.assertEqual(choose('exhaustive', p, k), best)

    def test_bad_selectors_are_caught(self):
        @selector('test_short')
        def short(p, k):
            return [0]

        p = self.problem()
        with self.assertRaisesRegex(ValueError, 'instead of'):
            choose('test_short', p, 2)
        with self.assertRaisesRegex(ValueError, 'Unknown selector'):
            choose('nope', p, 2)
        with self.assertRaisesRegex(ValueError, 'Cannot keep'):
            choose('greedy', p, 7)
        with self.assertRaisesRegex(ValueError, 'exceed'):
            choose('exhaustive:limit=2', p, 3)
        with self.assertRaisesRegex(ValueError, 'already'):
            selector('greedy')(short)

    def test_combiners(self):
        s = fake()
        total = combiner('sum').combine(s.scores, None, s.members)
        self.assertTrue(torch.equal(total, s.scores.sum(1)))
        self.assertTrue(torch.equal(combiner('mean').combine(s.scores, None, s.members), total / 6))
        self.assertEqual(combiner('sum').luts(s.members, 5), 5 * (3 * 3 + 4 + 5))
        mixed = [dict(s.members[0]), dict(s.members[1], scale=.9)]
        self.assertIsNone(combiner('sum').luts(mixed, 5))
        self.assertEqual(set(COMBINERS), {'sum', 'mean'})


if __name__ == '__main__':
    unittest.main()
