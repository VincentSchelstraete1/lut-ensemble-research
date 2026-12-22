"""End to end on the smoke rows (5,120 training rows): train, cache, select, explore, reproduce."""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from helpers import BASELINES, ROOT, equal
from lutens import experiment
from lutens.cli import main
from lutens.combine import COMBINERS, Combiner, register
from lutens.data import dataset_path, load
from lutens.device import setup
from lutens.hardware.estimate import estimate
from lutens.models.ensemble import seed_all
from lutens.runs import open_run
from lutens.scores import extract
from lutens.train import fit

try:
    dataset_path()
    HAVE_DATA = True
except FileNotFoundError:
    HAVE_DATA = False
P = 'jsc-cernbox-v2'


def cli(*args):
    with contextlib.redirect_stdout(io.StringIO()) as out:
        main([str(a) for a in (*args, '--device', 'cpu')])
    return out.getvalue()


class Workspace(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not HAVE_DATA:
            raise unittest.SkipTest('needs the CERNBox file')
        setup('cpu')
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.dir = Path(tmp.name)

    @classmethod
    def train(cls, name, out, members=4, seed=1101, *more):
        cli('train', '--config', BASELINES[name], '--members', members, '--seed', seed, '--smoke',
            '--out', cls.dir / out, *more)
        return cls.dir / out


class StudyRegression(Workspace):
    """The new trainer reproduces study.py exactly for NeuraLUT."""

    def test_same_as_study(self):
        root = self.dir / 'study'
        paths = [ROOT / 'src', ROOT / 'examples/jet_substructure', ROOT / 'examples']
        git = subprocess.check_output(['git', 'rev-parse', '--absolute-git-dir'], cwd=ROOT, text=True).strip()
        # study.py reads runs/jsc_cernbox.h5 and calls git in the current directory.
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), GIT_DIR=git, GIT_WORK_TREE=str(ROOT))
        cwd = self.dir / 'cwd'
        (cwd / 'runs').mkdir(parents=True)
        (cwd / 'runs/jsc_cernbox.h5').symlink_to(dataset_path().resolve())

        def study(*args):
            p = subprocess.run([sys.executable, str(ROOT / 'examples/jet_substructure/study.py'), *map(str, args)],
                               cwd=cwd, env=env, capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr[-2000:])

        study('prepare', '--root', root)
        for stage in ('train', 'select', 'explore'):
            study(stage, '--root', root, '--members', 4, '--seed', 1101, '--smoke')
        old_dir = root / 'smoke-xs4-1101'
        old, new = open_run(old_dir), open_run(self.train('xs-neuralut', 'new'))
        self.assertTrue(old.legacy and not new.legacy)
        self.assertEqual(old.rows, new.rows)
        self.assertEqual(old.config['specs'], new.config['specs'])
        a, b = old._saved(), new._saved()
        self.assertEqual(a['epoch'], b['epoch'])
        equal(self, a['weights'], b['weights'], 'trained weights')
        self.assertEqual(old.recorded_checkpoint(), new.recorded_checkpoint())
        history = [[json.loads(l) for l in (r.path.parent / 'epochs.jsonl').read_text().splitlines()] for r in (old, new)]
        self.assertEqual([(h['train_loss'], h['validation']) for h in history[0]],
                         [(h['train_loss'], h['checkpoint']) for h in history[1]])
        # The cached scores of study.py equal ours. v2 cuts the old pruning rows in two.
        cache = self.dir / 'scores'
        s = {role: extract(old, P, role, True, cache=cache) for role in ('select', 'combine', 'explore')}
        for path, mine in (('pruning', [s['select'], s['combine']]), ('explore', [s['explore']])):
            with np.load(old_dir / f'{path}-members.npz') as f:
                np.testing.assert_array_equal(f['scores'], np.concatenate([m.scores.numpy() for m in mine]))
                np.testing.assert_array_equal(f['labels'], np.concatenate([m.labels.numpy() for m in mine]))
                np.testing.assert_array_equal(f['ids'], np.concatenate([m.rows for m in mine]))
        # Same subsets, same explore metrics.
        saved = json.loads((old_dir / 'exploration.json').read_text())['metrics']
        for key, m in saved.items():
            choice = dict(members=[s['explore'].ids[int(i)] for i in key.split(',')], params=None)
            got = experiment.evaluate_choice(s['explore'], choice, 'sum')
            for mine, theirs in (('tie_split_accuracy_pct',) * 2, ('loss',) * 2, ('recall',) * 2, ('ties', 'code_ties')):
                self.assertEqual(got[mine], m[theirs], (key, mine))
        before = sorted(p.name for p in old_dir.iterdir())
        cli('check', old_dir, new.path.parent)
        self.assertEqual(before, sorted(p.name for p in old_dir.iterdir()))


class Repeatability(Workspace):
    def test_every_architecture_trains_and_repeats(self):
        for name in ('s-logicnets', 'xxs-polylut'):
            with self.subTest(name=name):
                a, b = (open_run(self.train(name, f'{name}-{i}', 2)) for i in range(2))
                self.assertEqual(a.checkpoint_sha256, b.checkpoint_sha256)
                self.assertEqual(*a.verify())
                r = a.record
                for key in ('commit', 'dirty', 'device', 'threads', 'versions', 'rows', 'dataset', 'cost'):
                    self.assertIn(key, r)
                self.assertEqual(r['device'], 'cpu')
        single = open_run(self.train('s-logicnets', 'single', 1, 7, '--layout', 'single'))
        self.assertEqual(*single.verify())

    def test_refusals(self):
        run = self.train('xxs-polylut', 'refuse', 1)
        with self.assertRaises(FileExistsError):
            self.train('xxs-polylut', 'refuse', 1)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            cli('train', '--config', BASELINES['xxs-polylut'], '--members', 1, '--seed', 1, '--out', self.dir / 'x')
        r = open_run(run)
        with self.assertRaisesRegex(ValueError, 'leak'):
            extract(r, P, 'select', smoke=False, cache=self.dir / 'c')
        with self.assertRaisesRegex(ValueError, 'optimistic'):
            extract(r, P, 'checkpoint', smoke=True, cache=self.dir / 'c')
        with (run / 'best.pt').open('ab') as f:
            f.write(b'x')
        with self.assertRaisesRegex(ValueError, 'changed after training'):
            open_run(run)


class Experiments(Workspace):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.runs = [cls.train('xs-neuralut', 'nl'), cls.train('xxs-polylut', 'pl', 2),
                    cls.train('s-logicnets', 'ln', 1, 5, '--layout', 'single')]
        cls.cache = cls.dir / 'cache'

    def select(self, out, runs, *more):
        cli('select', '--run', *runs, '--smoke', '--cache', self.cache, '--out', self.dir / out, *more)
        return self.dir / out

    def test_homogeneous(self):
        out = self.select('homo', self.runs[:1], '--keep', 1, 2, '--selectors', 'accuracy', 'greedy', 'exhaustive',
                          'random', '--random-seeds', 3)
        text = cli('explore', out, '--cache', self.cache)
        self.assertIn('unpruned', text)
        cli('explore', out, '--cache', self.cache)   # an exact repeat is accepted
        table = experiment.report([out])
        self.assertEqual(len(table), 1 + 2 * 4)
        self.assertEqual(set(table[table.selector == 'random'].n), {3})
        self.assertTrue(table.est_luts.notna().all())
        # Results of a cached subset equal those of a physically pruned network.
        f, _ = experiment.frozen(out)
        run = open_run(self.runs[0])
        x = load(P, ['explore'], True)['explore']
        for c, r in zip(f['choices'], json.loads((out / 'exploration.json').read_text())['results']):
            ids = [int(m.split(':')[1]) for m in c['members']]
            small = run.model().keep(ids)
            correct = int((small(x.x).argmax(1) == x.y).sum())
            self.assertEqual(correct, r['metrics']['correct'])
            self.assertAlmostEqual(estimate(small).luts, c['estimated_circuit_luts'])

    def test_heterogeneous_pool(self):
        out = self.select('hetero', self.runs, '--keep', 3, '--selectors', 'greedy')
        cli('explore', out, '--cache', self.cache)
        f, _ = experiment.frozen(out)
        self.assertEqual([m['architecture'] for m in f['pool']], ['neuralut'] * 4 + ['polylut'] * 2 + ['logicnets'])
        self.assertTrue(all(c > 0 for c in f['member_luts']))
        self.assertTrue(all(c['estimated_circuit_luts'] is None for c in f['choices']))
        self.assertTrue(experiment.report([out]).est_luts.isna().all())

    def test_freeze(self):
        out = self.select('frozen', self.runs[:1], '--keep', 2, '--selectors', 'accuracy')
        text = (out / 'selection.json').read_text()
        (out / 'selection.json').write_text(text.replace('accuracy', 'accuracz', 1))
        with self.assertRaisesRegex(ValueError, 'frozen'):
            cli('explore', out, '--cache', self.cache)
        (out / 'selection.json').write_text(text)
        cli('explore', out, '--cache', self.cache)
        with self.assertRaises(FileExistsError):
            self.select('frozen', self.runs[:1], '--keep', 2, '--selectors', 'accuracy')

    def test_fitted_combiner_sees_only_combine_rows(self):
        """A throwaway combiner proves the plumbing for learned weights and stacking."""
        seen = []

        def fit(scores, labels, members):
            seen.append((scores.clone(), labels.clone()))
            return dict(weights=[1.0 + i for i in range(scores.size(1))])

        register(Combiner('test_fitted', fit=fit, combine=lambda s, p, members:
                          (s * s.new_tensor(p['weights']).view(1, -1, 1)).sum(1)))
        self.addCleanup(COMBINERS.pop, 'test_fitted')
        out = self.select('fitted', self.runs[:1], '--keep', 2, '--selectors', 'greedy', '--combiner', 'test_fitted')
        run = open_run(self.runs[0])
        rows = extract(run, P, 'combine', True, cache=self.cache)
        self.assertEqual([s.size(1) for s, _ in seen], [4, 2])   # after selection, on the kept members
        self.assertTrue(all(torch.equal(l, rows.labels) for _, l in seen))
        self.assertTrue(torch.equal(seen[0][0], rows.scores))
        cli('explore', out, '--cache', self.cache)
        self.assertEqual(len(seen), 2)   # never refitted
        with self.assertRaisesRegex(ValueError, 'kept separate'):
            self.select('bad', self.runs[:1], '--keep', 2, '--select-with', 'test_fitted')

    def test_fine_tuning_a_pruned_model(self):
        run = open_run(self.runs[0])
        small, data = run.model().keep([0, 2]), load(P, ['train', 'checkpoint'], True)
        before = {k: v.clone() for k, v in small.state_dict().items()}
        out = self.dir / 'tuned'
        out.mkdir()
        seed_all(1)
        with contextlib.redirect_stdout(io.StringIO()):
            fit(small, dict(run.config['training'], epochs=2), data['train'], data['checkpoint'], out)
        self.assertTrue((out / 'best.pt').exists())
        self.assertFalse(all(torch.equal(v, before[k]) for k, v in small.state_dict().items()))


if __name__ == '__main__':
    unittest.main()
