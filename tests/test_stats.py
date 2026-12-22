"""Statistics and member analysis against known answers and slow, obvious recalculations."""
import json
import math
import unittest
from itertools import permutations
from unittest import mock

import numpy as np
import torch
from scipy import stats as reference
from sklearn.metrics import confusion_matrix

from lutens import stats
from lutens.analyze import analyze, votes
from lutens.data import CLASSES
from lutens.scores import MemberScores
from lutens.train import dump
from test_pipeline import Workspace, cli
from test_scores import fake


class Statistics(unittest.TestCase):
    def test_t_quantiles_equal_scipy(self):
        for df in (1, 2, 3, 4, 5, 9, 10, 31, 100):
            self.assertAlmostEqual(stats.t_quantile(df), reference.t.ppf(.975, df), places=6)

    def test_describe(self):
        v = [70.1, 71.9, 70.4]
        d = stats.describe(v)
        low, high = reference.t.interval(.95, 2, np.mean(v), reference.sem(v))
        for got, want in ((d['mean'], np.mean(v)), (d['sd'], np.std(v, ddof=1)), (d['low'], low), (d['high'], high)):
            self.assertAlmostEqual(got, want, places=6)
        self.assertEqual(stats.describe([5]), dict(n=1, mean=5, sd=None, low=None, high=None))
        self.assertIsNone(stats.describe([]))

    def test_paired(self):
        a, b = {1: 71., 2: 72., 3: 70.5, 9: 0.}, {1: 70., 2: 70.5, 3: 70., 8: 99.}
        c = stats.paired(a, b)
        d = np.array([1, 1.5, .5])
        self.assertEqual((c['seeds'], c['n'], c['wins'], c['p'], c['smallest_p']), ([1, 2, 3], 3, 3, .25, .25))
        self.assertAlmostEqual(c['mean'], 1)
        # Hedges' g for paired data, from its definition with the exact correction for df = 2
        self.assertAlmostEqual(c['effect'], d.mean() / d.std(ddof=1) / math.sqrt(math.pi))
        self.assertIsNone(stats.paired({1: 1.}, {2: 1.}))
        self.assertIsNone(stats.paired({1: 1.}, {1: 2.})['p'])
        same = stats.paired({1: 1., 2: 2., 3: 3.}, {1: 1., 2: 2., 3: 3.})
        self.assertEqual((same['p'], same['effect']), (1., None))

    def test_sign_flip_equals_scipy(self):
        d = np.random.default_rng(0).normal(.4, 1, 9)
        want = reference.permutation_test((d,), np.mean, permutation_type='samples', n_resamples=np.inf).pvalue
        self.assertAlmostEqual(stats.sign_flip(d), want)

    def test_holm(self):
        got = stats.holm([.01, None, .04, .03])
        self.assertIsNone(got[1])
        for g, w in zip([got[0], got[2], got[3]], (.03, .06, .06)):
            self.assertAlmostEqual(g, w)

    def test_three_seeds_never_support_a_claim_and_six_can(self):
        for n, want in ((1, 'one seed'), (3, 'exploratory'), (5, 'exploratory'), (6, 'supported')):
            c = stats.paired({s: 80. + s / 100 for s in range(n)}, {s: 60. for s in range(n)})
            self.assertEqual(stats.judge([c])[0]['reading'], want)
        noise = stats.paired(dict(enumerate([1., -1, 2, -2, 1, -1.5])), dict.fromkeys(range(6), 0.))
        self.assertEqual(stats.judge([noise])[0]['reading'], 'not shown')
        # The same result among many looks is no longer enough.
        many = [stats.paired({s: 80. for s in range(6)}, {s: 60. for s in range(6)}) for _ in range(2)]
        self.assertEqual({c['reading'] for c in stats.judge(many)}, {'not shown'})

    def experiment(self, seed, size, results, context='100 epochs', model='M'):
        return dict(pool=[(model, seed)] * size, context=context,
                    results=[dict(method=m, keep=k, accuracy=a, luts=l) for m, k, a, l in results])

    def test_pruning_across_seeds(self):
        e = [self.experiment(s, 4, [('unpruned', 4, 70. + s, 400), ('greedy', 2, 69. + s, 200), ('random', 2, 60., 200),
                                    ('random', 2, 64., 200)]) for s in (1, 2, 3)]
        e += [self.experiment(s, 2, [('unpruned', 2, 68., 210)]) for s in (1, 2)]
        e += [self.experiment(1, 2, [('unpruned', 2, 99., 210)], context='300 epochs')]   # another budget never mixes in
        e += [dict(self.experiment(1, 1, [('unpruned', 2, 99., 1)]), pool=[('M', 1), ('M', 2)])]   # two checkpoints
        r = stats.across_experiments(e)
        c = {x['against']: x for x in r['comparisons']}
        self.assertEqual({k: (x['n'], round(x['mean'], 9)) for k, x in c.items()},
                         dict(random=(3, 9.), direct=(2, 2.5), unpruned=(3, -1.)))
        s = {(x['group'], x['method'], x['keep']): x for x in r['summaries']}
        random = s['M, 4 members, 100 epochs', 'random', 2]
        self.assertEqual((random['n'], random['mean'], random['sd']), (3, 62., 0.))   # subsets are not seeds
        greedy = s['M, 4 members, 100 epochs', 'greedy', 2]
        self.assertAlmostEqual(greedy['retention']['mean'], np.mean([100 * (69 + i) / (70 + i) for i in (1, 2, 3)]))
        self.assertEqual(greedy['luts_saved']['mean'], 50)

    def test_unknown_costs_stay_unknown(self):
        e = [self.experiment(1, 4, [('unpruned', 4, 70., 400), ('greedy', 2, 69., None)])]
        row = [x for x in stats.across_experiments(e)['summaries'] if x['method'] == 'greedy'][0]
        self.assertIsNone(row['luts_saved'])

    def test_sizes(self):
        rows = [dict(group='M', members=n, seed=s, accuracy=60. + n + s) for n in (1, 4, 8) for s in (1, 2, 3) if (n, s) != (8, 3)]
        r = stats.sizes_across_seeds(rows)
        self.assertEqual([(c['members'], c['against'], c['n'], c['mean']) for c in r['comparisons']], [(4, 1, 3, 3.), (8, 4, 2, 4.)])


def on_select(s):
    return MemberScores(s.scores, s.codes, s.labels, s.rows, s.members, dict(s.meta, role='select'))


class MemberAnalysis(unittest.TestCase):
    def setUp(self):
        self.s = on_select(fake(rows=600, members=4))
        self.r = analyze(self.s)

    def test_against_slow_loops(self):
        s, r = self.s, self.r
        n, m = len(s.labels), len(s.members)
        vote = np.zeros((n, m, 5))
        for i in range(n):
            for j in range(m):
                top = [c for c in range(5) if s.scores[i, j, c] == s.scores[i, j].max()]
                vote[i, j, top] = 1 / len(top)
        self.assertGreater((vote.max(-1) < 1).mean(), .01)   # ties do occur here
        y = s.labels.numpy()
        credit = np.array([[vote[i, j, y[i]] for j in range(m)] for i in range(n)])
        for i in range(m):
            self.assertAlmostEqual(r['members'][i]['accuracy'], 100 * credit[:, i].mean())
            for a in range(5):
                np.testing.assert_allclose(r['members'][i]['confusion'][a], 100 * vote[y == a, i].mean(0))
            for j in range(m):
                self.assertAlmostEqual(r['pairs']['agreement'][i][j], 100 * np.mean([np.minimum(vote[k, i], vote[k, j]).sum() for k in range(n)]))
                self.assertAlmostEqual(r['pairs']['error_correlation'][i][j], np.corrcoef(credit[:, i], credit[:, j])[0, 1])
                self.assertAlmostEqual(r['pairs']['rescue'][i][j], 100 * np.mean([max(credit[k, j] - credit[k, i], 0) for k in range(n)]))
        self.assertAlmostEqual(r['ensemble']['any_member'], 100 * credit.max(1).mean())

    def test_relations_that_must_hold(self):
        e, members = self.r['ensemble'], self.r['members']
        self.assertGreaterEqual(e['any_member'], e['best_member'])
        counts = np.bincount(self.s.labels.numpy(), minlength=5) / len(self.s.labels)
        for x in (e, *members):   # the diagonal of the confusion matrix is the accuracy
            self.assertAlmostEqual(np.dot(x['recall'], counts), x['accuracy'])
            np.testing.assert_allclose(np.sum(x['confusion'], 1), 100)
        for i, j in permutations(range(4), 2):   # what j adds to i minus what i adds to j is their difference
            self.assertAlmostEqual(self.r['pairs']['rescue'][i][j] - self.r['pairs']['rescue'][j][i], members[j]['accuracy'] - members[i]['accuracy'])

    def test_without_ties_it_is_the_ordinary_confusion_matrix(self):
        x = torch.randn(400, 5, generator=torch.Generator().manual_seed(0))
        y = torch.arange(400) % 5
        from lutens.analyze import confusion
        np.testing.assert_allclose(confusion(votes(x), y), 100 * confusion_matrix(y, x.argmax(1), normalize='true'))

    def test_twins_and_opposites(self):
        s = self.s
        twins = MemberScores(s.scores[:, [0, 0]], s.codes[:, [0, 0]], s.labels, s.rows, s.members[:2], s.meta)
        p = analyze(twins)['pairs']
        self.assertAlmostEqual(p['agreement'][0][1], 100)
        self.assertAlmostEqual(p['error_correlation'][0][1], 1)
        self.assertEqual(p['rescue'][0][1], 0)
        half = torch.arange(len(s.labels)) % 2 == 0   # each is right exactly where the other is wrong
        right, wrong = torch.nn.functional.one_hot(s.labels, 5), torch.nn.functional.one_hot((s.labels + 1) % 5, 5)
        codes = torch.stack([torch.where(half[:, None], right, wrong), torch.where(half[:, None], wrong, right)], 1).int()
        info = [dict(m, scale=1., offset=0.) for m in s.members[:2]]
        r = analyze(MemberScores(codes.float(), codes, s.labels, s.rows, info, s.meta))
        self.assertAlmostEqual(r['pairs']['error_correlation'][0][1], -1)
        self.assertEqual((r['pairs']['agreement'][0][1], r['ensemble']['any_member']), (0, 100))

    def test_a_sum_can_be_right_where_every_member_is_wrong(self):
        s = self.s   # each member puts another wrong class first and the right one second
        y = torch.nn.functional.one_hot(s.labels, 5)
        codes = torch.stack([y * 2 + torch.nn.functional.one_hot((s.labels + k) % 5, 5) * 3 for k in (1, 2)], 1).int()
        info = [dict(m, scale=1., offset=0., bits=3) for m in s.members[:2]]
        e = analyze(MemberScores(codes.float(), codes, s.labels, s.rows, info, s.meta))['ensemble']
        self.assertEqual((e['any_member'], e['accuracy'], e['missed']), (0, 100, 0))

    def test_order_only_relabels(self):
        order = [2, 0, 3, 1]
        s = self.s   # subset() keeps the original order, so this is done by hand
        r = analyze(MemberScores(s.scores[:, order], s.codes[:, order], s.labels, s.rows, [s.members[i] for i in order], s.meta))
        self.assertAlmostEqual(r['ensemble']['accuracy'], self.r['ensemble']['accuracy'])
        self.assertAlmostEqual(r['pairs']['agreement'][0][1], self.r['pairs']['agreement'][2][0])

    def test_one_member_has_no_pairs(self):
        r = analyze(self.s.subset([1]))
        self.assertIsNone(r['ensemble']['mean_agreement'])
        self.assertIsNone(r['members'][0]['loss_without'])
        json.dumps(r, allow_nan=False)

    def test_other_roles_are_refused(self):
        for role in ('explore', 'combine', 'checkpoint', 'final_test'):
            with self.assertRaisesRegex(ValueError, 'select role'):
                analyze(MemberScores(self.s.scores, self.s.codes, self.s.labels, self.s.rows, self.s.members, dict(self.s.meta, role=role)))


class AnalysisCommand(Workspace):
    def test_commands(self):
        from lutens import data, scores
        run = self.train('xs-neuralut', 'a')
        before = {f.name: f.read_bytes() for f in run.iterdir()}
        asked = []
        def watch(protocol, names, *args, **kwargs):
            asked.extend(names)
            return data.load(protocol, names, *args, **kwargs)
        with mock.patch.object(scores, 'load', watch):
            text = cli('analyze', run, '--smoke', '--out', self.dir / 'analysis', '--cache', self.dir / 'cache')
        self.assertEqual(asked, ['select'])   # no other rows are even opened
        self.assertIn('error correlation', text)
        a = json.loads((self.dir / 'analysis/analysis.json').read_text())
        self.assertEqual((a['role'], len(a['members']), a['classes']), ('select', 4, [c[2:] for c in CLASSES]))
        self.assertEqual(before, {f.name: f.read_bytes() for f in run.iterdir()})
        with self.assertRaises(FileExistsError):
            cli('analyze', run, '--smoke', '--out', self.dir / 'analysis', '--cache', self.dir / 'cache')

        # The same numbers as the pruning tool, which computes them on its own path.
        cli('select', '--run', run, '--keep', 1, 3, '--smoke', '--selectors', 'accuracy', 'random', '--random-seeds', 2,
            '--out', self.dir / 'e', '--cache', self.dir / 'cache')
        cli('explore', self.dir / 'e', '--cache', self.dir / 'cache')
        s = json.loads((self.dir / 'e/selection.json').read_text())
        full, best = s['choices'][0]['select_metrics'], s['choices'][1]
        self.assertEqual((full['tie_split_accuracy_pct'], full['loss']), (a['ensemble']['accuracy'], a['ensemble']['loss']))
        self.assertAlmostEqual(best['select_metrics']['tie_split_accuracy_pct'], a['ensemble']['best_member'])
        text = cli('report', self.dir / 'e', '--seeds')
        self.assertIn('one seed', text)
        self.assertNotIn('supported', text)
