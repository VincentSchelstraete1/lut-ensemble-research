"""Fine-tuning starts from exactly the pruned weights, changes nothing else, and survives interruptions."""
import json
import os
import shutil
import signal
import subprocess
import sys
import time

import torch

from helpers import equal
from lutens.data import load
from lutens.device import setup
from lutens.finetune import finetune, finetune_config
from lutens.runs import open_run
from lutens.train import evaluate, file_hash, resume_run
from test_pipeline import P, Workspace, cli

TUNE = ('--keep', 2, '--epochs', 4, '--learning-rate', 3e-4)


class Finetune(Workspace):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.big = cls.train('xs-neuralut', 'big')
        cls.choice = cls.dir / 'choice'
        cli('select', '--run', cls.big, '--keep', 2, '--selectors', 'greedy', 'random:seed=0', '--smoke',
            '--cache', cls.dir / 'c', '--out', cls.choice)
        cls.kept = {c['selector']: [int(m.split(':')[1]) for m in c['members']]
                    for c in json.loads((cls.choice / 'selection.json').read_text())['choices']}

    def test_starts_from_the_pruned_weights_and_is_an_ordinary_run(self):
        before = {p.name: file_hash(p) for p in self.big.iterdir()}
        out = self.dir / 'tuned'
        text = cli('finetune', self.choice, '--selector', 'greedy', *TUNE, '--out', out)
        self.assertIn('before', text)
        self.assertEqual(before, {p.name: file_hash(p) for p in self.big.iterdir()})
        big, run = open_run(self.big), open_run(out)
        small = big.model().keep(self.kept['greedy'])
        equal(self, small.state_dict(), torch.load(out / 'start.pt'), 'start')
        data = load(P, ['checkpoint'], True)['checkpoint']
        self.assertEqual(run.record['start_checkpoint'], evaluate(small, data.x, data.y))
        moved = [k for k, v in run.model().state_dict().items() if not torch.equal(v, small.state_dict()[k])]
        self.assertTrue(any('ensemble.1.' in k for k in moved) and any('ensemble.2.' in k for k in moved), moved)
        # The fixed connections stay those of the kept members.
        self.assertFalse([k for k in moved if 'mask' in k])
        self.assertEqual(*run.verify())
        self.assertEqual(run.rows, big.rows)
        s = run.config['start']
        self.assertEqual((s['checkpoint_sha256'], s['kept_members'], s['trained_members'], s['selector']),
                         (big.checkpoint_sha256, self.kept['greedy'], 4, 'greedy'))
        self.assertNotEqual(run.config['name'], big.config['name'])   # or it would pass as trained from scratch
        lr = [json.loads(l)['lr'] for l in (out / 'epochs.jsonl').read_text().splitlines()]
        self.assertEqual(lr[0], 3e-4)
        self.assertTrue(all(a > b > 0 for a, b in zip(lr, lr[1:])) and lr[-1] < lr[0] / 2, lr)   # one whole cosine
        cli('select', '--run', out, '--keep', 2, '--selectors', 'accuracy', '--smoke', '--cache', self.dir / 'c', '--out', self.dir / 'score')
        cli('explore', self.dir / 'score', '--cache', self.dir / 'c')

    def test_the_whole_ensemble_is_a_control_with_the_same_batches(self):
        whole, a = finetune_config(self.choice, 'unpruned', 4, 4, 3e-4)
        part, b = finetune_config(self.choice, 'random:seed=0', 2, 4, 3e-4)
        self.assertEqual(whole['training'], part['training'])
        self.assertEqual((a.n_members, b.n_members), (4, 2))
        self.assertEqual(part['start']['kept_members'], self.kept['random:seed=0'])
        self.assertEqual(len({whole['name'], part['name'], finetune_config(self.choice, 'greedy', 2, 4, 3e-4)[0]['name'],
                              finetune_config(self.choice, 'greedy', 2, 4, 1e-4)[0]['name']}), 4)

    def test_refusals(self):
        cpu = setup('cpu')
        for args in (('greedy', 3, 4, 1e-3), ('mine', 2, 4, 1e-3), ('greedy', 2, 0, 1e-3), ('greedy', 2, 4, 0.), ('greedy', 2, 4, float('nan'))):
            with self.assertRaises(ValueError, msg=args):
                finetune(self.choice, *args, self.dir / 'never', cpu)
        self.assertFalse((self.dir / 'never').exists())
        other = self.dir / 'edited'
        shutil.copytree(self.choice, other)
        (other / 'selection.json').write_text((other / 'selection.json').read_text().replace('"greedy"', '"clever"'))
        with self.assertRaisesRegex(ValueError, 'changed after it was frozen'):
            finetune_config(other, 'clever', 2, 4, 1e-3)
        # The same folder now holds other weights than those the choice was made for.
        moved = self.dir / 'moved'
        shutil.copytree(self.big, moved)
        cli('select', '--run', moved, '--keep', 2, '--selectors', 'greedy', '--smoke', '--cache', self.dir / 'c', '--out', self.dir / 'stale')
        shutil.rmtree(moved)
        self.train('xs-neuralut', 'moved', 4, 1102)
        with self.assertRaisesRegex(ValueError, 'changed after selection'):
            finetune_config(self.dir / 'stale', 'greedy', 2, 4, 1e-3)
        cli('select', '--run', self.big, self.train('xs-neuralut', 'second', 1, 7), '--keep', 2, '--selectors', 'accuracy',
            '--smoke', '--cache', self.dir / 'c', '--out', self.dir / 'pool')
        with self.assertRaisesRegex(ValueError, 'one trained ensemble'):
            finetune_config(self.dir / 'pool', 'accuracy', 2, 4, 1e-3)


class FinetuneResume(Workspace):
    def test_killed_and_resumed_equals_uninterrupted(self):
        big = self.train('xs-neuralut', 'big')
        choice = self.dir / 'choice'
        cli('select', '--run', big, '--keep', 2, '--selectors', 'greedy', '--smoke', '--cache', self.dir / 'c', '--out', choice)
        whole, broken, early = (self.dir / n for n in ('whole', 'broken', 'early'))

        def command(out):
            return [sys.executable, '-W', 'ignore', '-m', 'lutens.cli', 'finetune', str(choice), '--selector', 'greedy', '--keep', '2',
                    '--epochs', '12', '--learning-rate', '3e-4', '--device', 'cpu', '--out', str(out)]
        p = [subprocess.Popen(command(o), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) for o in (whole, broken)]
        epochs, end = broken / 'epochs.jsonl', time.monotonic() + 90
        while not (epochs.exists() and epochs.read_bytes().count(b'\n') >= 4):
            self.assertIsNone(p[1].poll(), 'finished or failed before it could be killed')
            self.assertLess(time.monotonic(), end)
            time.sleep(.002)
        os.kill(p[1].pid, signal.SIGKILL)
        p[1].communicate()
        self.assertEqual((p[0].communicate()[1], p[0].returncode), (b'', 0))
        # As if stopped before its first epoch ended.
        early.mkdir()
        shutil.copyfile(whole / 'start.pt', early / 'start.pt')
        r = {k: v for k, v in json.loads((whole / 'run.json').read_text()).items() if k not in ('best_epoch', 'checkpoint', 'sha256', 'cost')}
        (early / 'run.json').write_text(json.dumps(dict(r, status='failed', error='interrupted')))
        for out in (broken, early):   # in new processes, as a user would
            q = subprocess.run([sys.executable, '-W', 'ignore', '-m', 'lutens.cli', 'resume', str(out)], capture_output=True, text=True)
            self.assertEqual(q.returncode, 0, q.stderr[-2000:])
            self.assertEqual(open_run(out).checkpoint_sha256, open_run(whole).checkpoint_sha256, out.name)
            self.assertEqual(open_run(out).record['start_checkpoint'], open_run(whole).record['start_checkpoint'])
        tampered = self.dir / 'tampered'
        tampered.mkdir()
        for name in ('run.json', 'start.pt'):
            shutil.copyfile(early / name, tampered / name)
        (tampered / 'run.json').write_text(json.dumps(dict(r, status='failed')))
        with (tampered / 'start.pt').open('ab') as f:
            f.write(b'x')
        with self.assertRaisesRegex(ValueError, 'start.pt changed'):
            resume_run(tampered, setup('cpu'))
