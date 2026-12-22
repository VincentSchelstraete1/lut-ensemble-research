"""Stopping, resuming and queueing. Processes are really killed here, and results must stay identical."""
import json
import os
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

import torch
import yaml

from helpers import BASELINES, ROOT
from lutens import device, queue
from lutens.device import provenance, setup
from lutens.train import in_use, only_process, resume_run
from test_pipeline import Workspace

LUTENS = [sys.executable, '-W', 'ignore', '-m', 'lutens.cli']


def start(*args):
    return subprocess.Popen([*LUTENS, *map(str, args)], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def finish(*args):
    p = start(*args)
    return p.wait(), p.stdout.read()


def lines(run):
    f = run / 'epochs.jsonl'
    return f.read_bytes().count(b'\n') if f.exists() else 0


def when(condition, process, seconds=60):
    """Wait for a moment inside a running process."""
    end = time.monotonic() + seconds
    while not condition():
        if process.poll() is not None or time.monotonic() > end:
            raise AssertionError(f'Too late or too slow: {process.stdout.read() if process.poll() is not None else ""}')
        time.sleep(.01)


def history(run):
    rows = [json.loads(l) for l in (run / 'epochs.jsonl').read_text().splitlines()]
    return [{k: v for k, v in r.items() if k != 'seconds'} for r in rows]


def record(run):
    return json.loads((run / 'run.json').read_text())


class Resuming:
    """Every architecture, killed without warning, resumed in a new process, against an uninterrupted run."""

    device = 'cpu'

    def check_resume(self, name, *kill_at):
        def args(out):
            return ('train', '--config', BASELINES[name], '--members', 2, '--seed', 5, '--smoke', '--snapshot-every', 10,
                    '--device', self.device, '--out', out)
        whole, broken = self.dir / 'whole', self.dir / 'broken'
        reference = start(*args(whole))
        for i, epoch in enumerate(kill_at):
            p = start(*(('resume', broken) if i else args(broken)))
            when(lambda: lines(broken) >= epoch, p)
            p.kill()
            p.wait()
            p.stdout.close()
            self.assertEqual(record(broken)['status'], 'running')   # it had no chance to say otherwise
            self.assertFalse(in_use(broken))
        code, text = finish('resume', broken)
        self.assertEqual(code, 0, text)
        self.assertEqual(reference.wait(), 0)
        reference.stdout.close()
        self.assertEqual(history(whole), history(broken))
        for f in ('best.pt', 'best-e0010.pt', 'best-e0020.pt'):
            self.assertEqual((whole / f).read_bytes(), (broken / f).read_bytes(), f)
        a, b = record(whole), record(broken)
        self.assertEqual([a[k] for k in ('best_epoch', 'checkpoint', 'sha256', 'config', 'rows')],
                         [b[k] for k in ('best_epoch', 'checkpoint', 'sha256', 'config', 'rows')])
        self.assertEqual(len(b['resumed']), len(kill_at))
        self.assertNotIn('resumed', a)
        self.assertFalse((whole / 'last.pt').exists() or (broken / 'last.pt').exists())
        self.assertNotEqual(finish('resume', broken)[0], 0)   # already complete


class ResumeNeuraLUT(Resuming, Workspace):
    def test_resume(self):
        self.check_resume('xs-neuralut', 3, 12)


class ResumeLogicNets(Resuming, Workspace):
    def test_resume(self):
        self.check_resume('s-logicnets', 9)


class ResumePolyLUT(Resuming, Workspace):
    def test_resume(self):   # its dropout draws from the global generator
        self.check_resume('xxs-polylut', 5, 11)


@unittest.skipUnless(torch.cuda.is_available(), 'needs an NVIDIA GPU')
class ResumeCuda(Resuming, Workspace):
    device = 'cuda'

    def test_resume(self):
        self.check_resume('xxs-polylut', 5, 11)


@unittest.skipUnless(torch.cuda.is_available(), 'needs an NVIDIA GPU')
class QueueCuda(Workspace):
    def test_each_run_records_the_card_it_was_given(self):
        cards = list(range(torch.cuda.device_count()))
        plan = self.dir / 'plan.yml'
        plan.write_text(yaml.safe_dump(dict(out=str(self.dir / 'out'), configs=['configs/logicnets/s.yml'], members=[1],
                                            seeds=[i + 1 for i in cards], smoke=True)))
        code, text = finish('queue', plan, '--device', 'cuda', '--gpus', *cards)
        self.assertEqual(code, 0, text)
        gpus = [record(self.dir / f'out/logicnets-s-n1-s{i + 1}')['gpu'] for i in cards]
        self.assertEqual(sorted(g['index'] for g in gpus), cards, gpus)
        self.assertEqual(len({g['uuid'] for g in gpus}), len(cards), gpus)


class ResumeSafety(Workspace):
    def stopped(self, name):
        run = self.dir / name
        p = start('train', '--config', BASELINES['s-logicnets'], '--members', 1, '--seed', 3, '--smoke', '--device', 'cpu',
                  '--out', run)
        when(lambda: (run / 'last.pt').exists(), p)
        p.terminate()
        p.wait()
        p.stdout.close()
        return run

    def test_a_polite_stop_is_recorded(self):
        r = record(self.stopped('polite'))
        self.assertEqual((r['status'], r['error']), ('failed', 'interrupted'))

    def test_a_changed_setup_is_refused_and_nothing_is_touched(self):
        run = self.stopped('changed')
        before = {f.name: f.read_bytes() for f in run.iterdir()}
        cpu = setup('cpu')
        with mock.patch('lutens.train.training_code', return_value='other'):
            with self.assertRaisesRegex(ValueError, 'training_code_sha256'):
                resume_run(run, cpu)
        with mock.patch('lutens.train.provenance', lambda d: dict(provenance(d), threads=8)):
            with self.assertRaisesRegex(ValueError, 'threads'):
                resume_run(run, cpu)
        with only_process(run), self.assertRaisesRegex(RuntimeError, 'in use'):
            resume_run(run, cpu)
        self.assertEqual(before, {f.name: f.read_bytes() for f in run.iterdir()})
        (run / 'epochs.jsonl').write_text('')
        with self.assertRaisesRegex(ValueError, 'does not reach epoch'):
            resume_run(run, cpu)

    def test_runs_of_earlier_versions_are_refused(self):
        old = self.dir / 'old'
        old.mkdir()
        (old / 'run.json').write_text(json.dumps(dict(kind='lutens-run', status='running')))
        with self.assertRaisesRegex(ValueError, 'version of lutens'):
            resume_run(old, setup('cpu'))


class QueuePlans(unittest.TestCase):
    def read(self, **changes):
        plan = dict(out='x', configs=['configs/neuralut/xs.yml'], members=[1, 4], seeds=[1, 2], epochs=3)
        plan = {k: v for k, v in dict(plan, **changes).items() if v is not None}
        with mock.patch.object(Path, 'read_text', autospec=True,
                               side_effect=lambda p, *a: yaml.safe_dump(plan) if p.name == 'plan' else p.read_bytes().decode()):
            return queue.read_plan('plan')

    def setUp(self):
        old = os.getcwd()
        os.chdir(ROOT)
        self.addCleanup(os.chdir, old)

    def test_plans(self):
        out, items = self.read()
        self.assertEqual([i.name for i in items], ['neuralut-xs-n1-s1', 'neuralut-xs-n4-s1', 'neuralut-xs-n1-s2', 'neuralut-xs-n4-s2'])
        for bad in (dict(epochs=None), dict(typo=1), dict(seeds=None), dict(members=[0]), dict(seeds=[1, 1]),
                    dict(layout='single')):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.read(**bad)
        for f in sorted((ROOT / 'plans').glob('*.yml')):
            self.assertTrue(queue.read_plan(f)[1], f)

    def test_gpus_must_be_named(self):
        for options in (dict(device='cuda'), dict(device='cpu', gpus=[0]), dict(device='cuda', gpus=[0, 0])):
            with self.assertRaises(ValueError):
                queue.run(ROOT / 'plans/smoke.yml', out='/nonexistent', **options)


# Stands in for one training run, so that failures and GPU assignment can be tested without a GPU.
STAND_IN = """
import fcntl, json, os, sys, time
from pathlib import Path
folder, config, behaviour = Path(sys.argv[1]), json.loads(sys.argv[2]), sys.argv[3]
folder.mkdir(exist_ok=True)
fcntl.flock(os.open(folder, os.O_RDONLY), fcntl.LOCK_EX)
tries = folder / 'tries'
tries.write_text((tries.read_text() if tries.exists() else '') + 'x')
def record(status, **more): (folder / 'run.json').write_text(json.dumps(dict(status=status, config=config, **more)))
record('running')
with open(folder.parent / 'events', 'a') as f: print(json.dumps([folder.name, os.environ.get('CUDA_VISIBLE_DEVICES'), os.environ.get('CUDA_DEVICE_ORDER'), time.time()]), file=f)
time.sleep(.6)
with open(folder.parent / 'events', 'a') as f: print(json.dumps([folder.name, 'end', None, time.time()]), file=f)
if behaviour == 'never' or (behaviour == 'once' and len(tries.read_text()) == 1):
    record('failed', error='RuntimeError(out of memory)')
    sys.exit(1)
if behaviour == 'dies': os._exit(9)
record('complete')
"""


class QueueScheduling(Workspace):
    def go(self, name, behaviour, **options):
        out = self.dir / name
        plan = self.dir / f'{name}.yml'
        plan.write_text(yaml.safe_dump(dict(out=str(out), configs=[str(ROOT / 'configs/neuralut/xs.yml')], members=[1, 2, 3, 4],
                                            seeds=[1], smoke=True)))
        def command(item, resume, device, threads, data):
            self.assertEqual(resume, (item.folder / 'run.json').exists())
            return [sys.executable, '-c', STAND_IN, str(item.folder), json.dumps(item.config), behaviour.get(item.name[-5:-3], '')]
        with mock.patch.object(queue, 'command', command), mock.patch.object(queue, 'say', lambda t: self.said.append(t)), \
                mock.patch('builtins.print'):
            missing = queue.run(plan, **options)
        self.events = [json.loads(l) for l in (out / 'events').read_text().splitlines()] if (out / 'events').exists() else []
        return missing, {i.name[-5:-3]: i for i in queue.read_plan(plan)[1]}

    def setUp(self):
        self.said = []

    def test_each_run_gets_one_gpu(self):
        missing, _ = self.go('gpus', {}, device='cuda', gpus=[0, 1])
        self.assertEqual(missing, 0)
        active = {}
        for name, gpu, order, _ in self.events:
            if gpu == 'end':
                del active[name]
            else:
                self.assertEqual(order, 'PCI_BUS_ID')
                self.assertNotIn(gpu, active.values())   # never two runs on one card
                active[name] = gpu
        self.assertEqual({e[1] for e in self.events} - {'end'}, {'0', '1'})

    def test_failures_stay_apart_and_are_retried_a_limited_number_of_times(self):
        missing, items = self.go('failures', dict(n1='once', n2='never', n3='dies'), jobs=4)
        self.assertEqual(missing, 2)
        self.assertEqual({k: queue.state(i)[0] for k, i in items.items()},
                         dict(n1='complete', n2='stopped', n3='stopped', n4='complete'))
        self.assertEqual({k: len((i.folder / 'tries').read_text()) for k, i in items.items()}, dict(n1=2, n2=2, n3=2, n4=1))
        self.assertTrue(any('GAVE UP' in s and 'out of memory' in s for s in self.said), self.said)

    def test_a_code_change_stops_new_runs(self):
        with mock.patch.object(queue, 'training_code', side_effect=['a', 'a', *['b'] * 100]):
            missing, items = self.go('code', {})
        self.assertEqual(missing, 3)
        self.assertTrue(any('training code changed' in s for s in self.said))

    def test_other_settings_and_runs_elsewhere_are_left_alone(self):
        folder = self.dir / 'mixed/neuralut-xs-n1-s1'
        folder.mkdir(parents=True)
        with only_process(folder.parent), self.assertRaisesRegex(RuntimeError, 'in use'):
            self.go('mixed', {})   # a second queue on the same folder
        (folder / 'run.json').write_text(json.dumps(dict(status='complete', config=dict(other=1))))
        before = (folder / 'run.json').read_bytes()
        missing, items = self.go('mixed', {}, jobs=3)
        self.assertEqual((missing, queue.state(items['n1'])[0]), (1, 'blocked'))
        self.assertEqual(before, (folder / 'run.json').read_bytes())
        r = record(items['n2'].folder)
        (items['n2'].folder / 'run.json').write_text(json.dumps(dict(r, status='running')))
        with only_process(items['n2'].folder):
            self.assertEqual(queue.state(items['n2'])[0], 'running')
        self.assertEqual(queue.state(items['n2'])[0], 'stopped')


class QueueInterrupted(Workspace):
    def test_stopping_and_killing_the_queue_changes_no_result(self):
        """The real command: stopped politely in mid-training, then killed outright, then left to finish."""
        def plan(name):
            path = self.dir / f'{name}.yml'
            path.write_text(yaml.safe_dump(dict(out=str(self.dir / name), configs=['configs/polylut/xxs.yml'],
                                                members=[1, 2], seeds=[4], smoke=True)))
            return 'queue', path, '--device', 'cpu', '--jobs', 2
        whole = start(*plan('whole'))
        a, b = (self.dir / f'broken/polylut-xxs-n{n}-s4' for n in (1, 2))
        p = start(*plan('broken'))
        when(lambda: lines(a) >= 3 and lines(b) >= 1, p)
        self.assertTrue(in_use(self.dir / 'broken'))
        p.send_signal(signal.SIGTERM)
        self.assertEqual(p.wait(), 1)
        self.assertIn('Stopping 2', p.stdout.read())
        p.stdout.close()
        self.assertEqual([record(r)['status'] for r in (a, b)], ['failed'] * 2)
        n = lines(b)
        p = start(*plan('broken'))
        when(lambda: lines(b) > n, p)
        p.kill()   # its runs carry on alone, and the next queue waits for them
        p.wait()
        p.stdout.close()
        code, text = finish(*plan('broken'))
        self.assertEqual(code, 0, text)
        self.assertNotIn('continuing', text)
        self.assertEqual(whole.wait(), 0)
        whole.stdout.close()
        for r in (a, b):
            other = self.dir / 'whole' / r.name
            self.assertEqual(history(other), history(r))
            self.assertEqual((other / 'best.pt').read_bytes(), (r / 'best.pt').read_bytes())


class GpuRecord(unittest.TestCase):
    """Reading nvidia-smi, from canned output: there is no NVIDIA GPU here."""
    TEXT = '0, GPU-aaaa, 535.10\n1, GPU-bbbb, 535.10\n'

    def card(self, position, text=TEXT, **env):
        with mock.patch.dict(os.environ, env), mock.patch('subprocess.check_output', return_value=text):
            for k in ('CUDA_VISIBLE_DEVICES', 'CUDA_DEVICE_ORDER'):
                if k not in env:
                    os.environ.pop(k, None)
            return device.physical_gpu(position)

    def test_physical_card(self):
        pci = dict(CUDA_DEVICE_ORDER='PCI_BUS_ID')
        self.assertEqual(self.card(0, CUDA_VISIBLE_DEVICES='1', **pci), dict(index=1, uuid='GPU-bbbb', driver='535.10'))
        self.assertEqual(self.card(1, **pci)['uuid'], 'GPU-bbbb')
        self.assertEqual(self.card(0, CUDA_VISIBLE_DEVICES='GPU-bb')['index'], 1)
        # Without the fixed order, CUDA may number the cards differently, so the record admits that.
        self.assertEqual(self.card(0, CUDA_VISIBLE_DEVICES='1'), dict(index=None, uuid=None, driver='535.10'))
        self.assertEqual(self.card(0, text='0, GPU-aaaa, 535.10\n')['index'], 0)
        with mock.patch('subprocess.check_output', side_effect=FileNotFoundError):
            self.assertEqual(device.physical_gpu(0), dict(index=None, uuid=None, driver=None))
        self.assertNotIn('gpu', provenance('cpu'))
