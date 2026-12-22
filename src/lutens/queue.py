"""Run a plan of experiments, a few at a time, and pick up after any interruption.

There is no queue file: what is done is read from the run folders, so the two cannot disagree. Each run
is a process of its own, which keeps failures apart and gives each run one GPU.
"""
import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import yaml

from .config import SMOKE_EPOCHS, run_config
from .device import git, training_code
from .train import in_use, only_process

KEYS = {'out', 'configs', 'members', 'seeds', 'epochs', 'layout', 'aggregation', 'snapshot_every', 'smoke'}
# States of a run. Only the first two are started.
PLANNED, STOPPED, RUNNING, COMPLETE, BLOCKED = 'planned', 'stopped', 'running', 'complete', 'blocked'


@dataclass(frozen=True)
class Item:
    folder: Path
    config: dict
    options: tuple   # of lutens train

    @property
    def name(self):
        return self.folder.name

    @property
    def log(self):
        return self.folder.with_name(self.name + '.log')


def read_plan(path, out=None):
    """(output folder, runs). `out` replaces the folder named in the plan. Every run is checked here, so a typo shows up now and not after hours."""
    p = yaml.safe_load(Path(path).read_text())
    if not isinstance(p, dict) or set(p) - KEYS or not {'out', 'configs', 'members', 'seeds'} <= set(p):
        raise ValueError(f'{path}: needs out, configs, members and seeds, and allows only {sorted(KEYS)}')
    smoke = p.get('smoke', False)
    epochs = p.get('epochs') or (SMOKE_EPOCHS if smoke else None)
    if epochs is None:
        raise ValueError(f'{path}: epochs is missing. There is no default budget.')
    more = dict(layout=p.get('layout', 'hybrid'), aggregation=p.get('aggregation', 'sum'),
                snapshot_every=p.get('snapshot_every', 0))
    out = Path(out or p['out'])
    items = []
    # One seed is finished for every size before the next seed starts.
    for seed, config, n in product(p['seeds'], map(Path, p['configs']), p['members']):
        name = f'{config.parent.name}-{config.stem}-n{n}{"-single" if more["layout"] == "single" else ""}-s{seed}'
        options = ('--config', config, '--members', n, '--seed', seed, '--epochs', epochs, '--layout', more['layout'],
                   '--aggregation', more['aggregation'], '--snapshot-every', more['snapshot_every'],
                   *(['--smoke'] if smoke else []))
        items.append(Item(out / name, run_config(config, n, seed, epochs, smoke=smoke, **more),
                          tuple(map(str, options))))
    if len({i.name for i in items}) != len(items):
        raise ValueError(f'{path}: two runs would have the same name')
    return out, items


def state(item):
    """(state, epochs done, remark), from the run folder alone."""
    if not item.folder.exists():
        return PLANNED, 0, ''
    try:
        record = json.loads((item.folder / 'run.json').read_text())
        same = record['config'] == json.loads(json.dumps(item.config))
        status = record['status']
    except (OSError, ValueError, KeyError) as e:
        return BLOCKED, 0, f'unreadable run.json ({type(e).__name__})'
    rows = item.folder / 'epochs.jsonl'
    done = rows.read_bytes().count(b'\n') if rows.exists() else 0
    if not same:
        return BLOCKED, done, 'the folder holds a run with other settings'
    if status == 'complete':
        return COMPLETE, done, ''
    if in_use(item.folder):
        return RUNNING, done, ''
    return STOPPED, done, record.get('error') or 'ended without a message'


def table(items):
    rows = [(i.name, *state(i), i.config['training']['epochs']) for i in items]
    width = max(len(r[0]) for r in rows)
    lines = [f'{name:{width}}  {s:8}  {done:>4}/{total} epochs  {remark}'.rstrip() for name, s, done, remark, total in rows]
    counts = Counter(r[1] for r in rows)
    return '\n'.join([*lines, ', '.join(f'{n} {s}' for s, n in counts.items())])


def command(item, resume, device, threads, data):
    more = ['--data', str(data)] if data else []
    if resume:   # device and threads come from the record
        return [sys.executable, '-m', 'lutens.cli', 'resume', str(item.folder), *more]
    return [sys.executable, '-m', 'lutens.cli', 'train', *item.options, '--device', device, '--threads', str(threads),
            '--out', str(item.folder), *more]


def environment(gpu):
    """A run sees only its own card, under the number that nvidia-smi shows."""
    env = dict(os.environ, PYTHONUNBUFFERED='1')
    if gpu is not None:
        env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(gpu))
    return env


def say(text):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), text, flush=True)


def run(path, device='cpu', gpus=None, jobs=1, threads=4, retries=1, data=None, out=None):
    """Work through a plan. `jobs` is the number of runs at once, per GPU if there are any.

    Returns the number of runs that are not complete at the end.
    """
    out, items = read_plan(path, out)
    if (device == 'cuda') != bool(gpus):
        raise ValueError('Name the GPUs to use, for example --device cuda --gpus 0 1')
    if len(set(gpus or [])) != len(gpus or []) or jobs < 1 or retries < 0:
        raise ValueError('Each GPU once, at least one job, and no negative number of retries')
    slots = [(gpu, j) for j in range(jobs) for gpu in gpus or [None]]   # both GPUs before a second run on one
    out.mkdir(parents=True, exist_ok=True)
    # A closed terminal also stops the queue, unless it was started with nohup.
    old = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGHUP) if signal.getsignal(s) != signal.SIG_IGN}
    active = {}
    try:
        with only_process(out):   # one queue per folder
            if git('status', '--porcelain') and not all(i.config['smoke'] for i in items):
                say('WARNING: the repository has uncommitted changes, and every run will record that.')
            work(items, slots, active, device, threads, retries, data)
    except KeyboardInterrupt:
        say(f'Stopping {len(active)} run(s). The same command continues them.')
        for item, p, _ in active.values():
            p.terminate()   # not SIGINT, which background processes may ignore
        for item, p, _ in active.values():
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:   # its last finished epoch is on disk
                p.kill()
                p.wait()
    finally:
        for s, handler in old.items():
            signal.signal(s, handler)
    print(table(items))
    return sum(state(i)[0] != COMPLETE for i in items)


def stop(*_):
    raise KeyboardInterrupt


def work(items, slots, active, device, threads, retries, data):
    code, tries, given_up = training_code(), Counter(), set()
    while True:
        for slot, (item, p, log) in list(active.items()):
            if p.poll() is None:
                continue
            log.close()
            del active[slot]
            s, done, remark = state(item)
            if s == COMPLETE:
                say(f'finished {item.name}')
            elif tries[item.name] > retries:
                given_up.add(item.name)
                say(f'GAVE UP on {item.name} after {done} epochs and {tries[item.name]} tries: '
                    f'{remark or f"exit code {p.returncode}"}. See {item.log}')
            else:
                say(f'{item.name} failed after {done} epochs and will be tried again: {remark or p.returncode}')
        busy = {i.name for i, _, _ in active.values()}
        states = {i.name: state(i)[0] for i in items if i.name not in busy | given_up}
        ready = [i for i in items if states.get(i.name) in (PLANNED, STOPPED)]
        # A run left behind by a killed queue still uses the machine, so it takes a place.
        elsewhere = [n for n, s in states.items() if s == RUNNING]
        if ready and training_code() != code:
            say('The training code changed, so nothing more is started: later runs would not match earlier ones.')
            ready = []
        for slot in slots:
            if ready and slot not in active and len(active) + len(elsewhere) < len(slots):
                item = ready.pop(0)
                resume = states[item.name] == STOPPED
                tries[item.name] += 1
                log = item.log.open('a')
                active[slot] = item, subprocess.Popen(
                    command(item, resume, device, threads, data), env=environment(slot[0]), stdout=log,
                    stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True), log
                say(f'{"continuing" if resume else "started"} {item.name}'
                    f'{"" if slot[0] is None else f" on GPU {slot[0]}"}')
        if not active and not ready and not elsewhere:
            return
        time.sleep(.5)
