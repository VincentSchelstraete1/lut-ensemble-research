"""Command line. Run `lutens COMMAND --help` for the options of one step.

  train     train one ensemble or one single network
  check     recompute a run's checkpoint-role metrics and compare them with its record
  select    choose members on the select role and freeze the choices
  explore   measure frozen choices on the explore role
  report    print a table over experiments
  cost      hardware report of a trained ensemble (estimated LUTs by default)
  export    write the Verilog of a trained, possibly pruned ensemble
  simulate  compare exported Verilog with the trained network, bit for bit
  time      measure training speed on synthetic data and extrapolate
  dashboard show experiments in the browser (read-only)
"""
import argparse
import json
import sys
import time
import warnings
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from . import experiment
from .config import SMOKE_EPOCHS, run_config
from .data import roles
from .device import CHOICES, ROOT, provenance, setup
from .hardware import BACKENDS
from .models.ensemble import build, member_ids
from .runs import open_run
from .train import evaluate, make_optimizer, train_run

DEFAULT_SELECTORS = ['accuracy', 'greedy', 'random']


def parser():
    p = argparse.ArgumentParser(prog='lutens', description=__doc__, allow_abbrev=False,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)

    def add(name, help, data=True):
        q = sub.add_parser(name, help=help, allow_abbrev=False)
        q.add_argument('--device', choices=CHOICES, default='auto')
        q.add_argument('--threads', type=int, default=4, help='CPU threads. Changing this changes results.')
        if data:
            q.add_argument('--data', type=Path, help='dataset file, default $LUTENS_JSC_CERNBOX or runs/jsc_cernbox.h5')
        return q

    def model_options(q):
        q.add_argument('--config', type=Path, required=True, help='baseline file in configs/')
        q.add_argument('--members', type=int, required=True)
        q.add_argument('--layout', choices=['hybrid', 'single'], default='hybrid',
                       help='hybrid: AmigoLUT shared input and output. single: one plain network.')

    q = add('train', 'train one run')
    model_options(q)
    q.add_argument('--seed', type=int, required=True)
    q.add_argument('--epochs', type=int, help=f'required, except with --smoke (default {SMOKE_EPOCHS})')
    q.add_argument('--aggregation', choices=['sum', 'mean'], default='sum')
    q.add_argument('--snapshot-every', type=int, default=0)
    q.add_argument('--smoke', action='store_true', help='2,048 training rows, for testing the pipeline only')
    q.add_argument('--out', type=Path, required=True, help='new run directory')

    q = add('check', 'verify a run')
    q.add_argument('runs', type=Path, nargs='+')
    q.add_argument('--quiet', action='store_true', help='do not print the metrics')

    q = add('select', 'choose and freeze members')
    q.add_argument('--run', type=Path, nargs='+', required=True, help='run directories or checkpoint files; several form a pool')
    q.add_argument('--keep', type=int, nargs='+', required=True)
    q.add_argument('--selectors', nargs='+', default=DEFAULT_SELECTORS,
                   help="names, with options as in 'random:seed=3'. Plain 'random' runs --random-seeds seeds.")
    q.add_argument('--random-seeds', type=int, default=32)
    q.add_argument('--combiner', default='sum')
    q.add_argument('--select-with', default='sum')
    q.add_argument('--smoke', action='store_true')
    q.add_argument('--out', type=Path, required=True, help='new experiment directory')
    q.add_argument('--cache', type=Path, help='score cache, default runs/scores')

    q = add('explore', 'measure frozen choices')
    q.add_argument('experiment', type=Path)
    q.add_argument('--cache', type=Path)

    q = add('report', 'print results', data=False)
    q.add_argument('experiments', type=Path, nargs='+')
    q.add_argument('--csv', type=Path)

    q = add('cost', 'hardware report', data=False)
    q.add_argument('run', type=Path)
    q.add_argument('--keep-members', type=int, nargs='+', help='positions to keep, default all')
    q.add_argument('--backend', choices=sorted(BACKENDS), default='estimate')
    q.add_argument('--combiner', default='sum')
    q.add_argument('--text', action='store_true', help='readable summary instead of JSON')

    q = add('export', 'write Verilog', data=False)
    q.add_argument('run', type=Path)
    q.add_argument('--keep-members', type=int, nargs='+', help='positions to keep, default all')
    q.add_argument('--combiner', default='sum')
    q.add_argument('--winner', action='store_true', help='also output the winning class, one clock later')
    q.add_argument('--out', type=Path, required=True, help='new directory')

    q = add('simulate', 'verify exported Verilog')
    q.add_argument('circuits', type=Path, nargs='+', help='directories written by lutens export')

    q = add('time', 'measure speed', data=False)
    model_options(q)
    q.add_argument('--seconds', type=float, default=10)

    sub.add_parser('dashboard', help='show experiments in the browser')   # options: dashboard/server/app.py
    return p


def benchmark(args, device):
    """Seconds per full-size epoch, from real training steps on random data."""
    c = run_config(args.config, args.members, 1, 1, args.layout)
    t = c['training']
    model = build(c['specs'], 1, c['layout']).to(device)

    x = torch.randn(t['batch_size'], c['specs'][0]['input_length'], device=device)
    y = torch.randint(0, c['specs'][0]['output_length'], (len(x),), device=device)
    optimizer = make_optimizer(model, t)

    def steps(n):
        start = time.monotonic()
        for _ in range(n):
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(model(x), y)
            loss.backward()
            optimizer.step()
        loss.item()   # wait for the device
        return time.monotonic() - start

    steps(3)
    n = max(5, int(args.seconds / (steps(5) / 5)))
    per_step = steps(n) / n
    ex, ey = x.repeat(8, 1), y.repeat(8)
    start = time.monotonic()
    evaluate(model, ex, ey)
    per_row = (time.monotonic() - start) / len(ex)
    r = roles(c['protocol'])
    epoch = per_step * -(-len(r['train']) // len(x)) + per_row * len(r['checkpoint'])
    return dict(name=c['name'], layout=c['layout'], members=args.members, device=str(device), steps_timed=n,
                ms_per_step=round(1000 * per_step, 2), seconds_per_epoch=round(epoch, 1),
                hours_per_100_epochs=round(epoch / 36, 2),
                parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))


def dashboard(argv):
    """The dashboard lives beside src/ and needs no training code, so no device or threads are set up."""
    sys.path.append(str(ROOT))
    from dashboard.server.app import main
    main(argv, prog='lutens dashboard')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['dashboard']:
        return dashboard(argv[1:])
    # Raised inside PyTorch 1.13 itself, once per process.
    warnings.filterwarnings('ignore', message='Positional args are being deprecated')
    p = parser()
    args = p.parse_args(argv)
    device = setup(args.device, args.threads)
    where = dict(device=device, data_path=getattr(args, 'data', None))
    if hasattr(args, 'cache'):
        where['cache'] = args.cache
    if args.command == 'train':
        epochs = args.epochs or (SMOKE_EPOCHS if args.smoke else None)
        if epochs is None:
            p.error('Pass --epochs. There is no default budget.')
        c = run_config(args.config, args.members, args.seed, epochs, args.layout, smoke=args.smoke,
                       aggregation=args.aggregation, snapshot_every=args.snapshot_every)
        r = train_run(c, args.out, device, args.data)
        print(f'{args.out}: best epoch {r["best_epoch"]}, {r["cost"]["train_seconds"]:.1f}s on {device}')
    elif args.command == 'check':
        for path in args.runs:
            run = open_run(path)
            got, want = run.verify(device, args.data)
            if got != want:
                sys.exit(f'{path}: MISMATCH on {device}. Recorded on {run.record.get("device")}.\n{got}\n{want}')
            shown = '' if args.quiet else f', checkpoint role {got["tie_split_accuracy_pct"]:.2f}%'
            print(f'{path}: OK, {run.label}{" (study.py run)" if run.legacy else ""}{shown}')
    elif args.command == 'select':
        names = [n for s in args.selectors
                 for n in ([f'random:seed={i}' for i in range(args.random_seeds)] if s == 'random' else [s])]
        choices = experiment.select(args.out, args.run, args.keep, names, args.combiner, args.select_with,
                                    args.smoke, **where)
        print(f'{args.out}: froze {len(choices)} choices. Next: lutens explore {args.out}')
    elif args.command == 'explore':
        experiment.explore(args.experiment, **where)
        print(experiment.report([args.experiment]).to_string(index=False, float_format='%.4f'))
    elif args.command == 'report':
        table = experiment.report(args.experiments)
        print(table.to_string(index=False, float_format='%.4f'))
        if args.csv:
            table.to_csv(args.csv, index=False)
    elif args.command == 'cost':
        model = open_run(args.run).model()
        positions = member_ids(args.keep_members or range(model.n_members), model.n_members)
        r = BACKENDS[args.backend](model, positions, args.combiner)
        print(r.text() if args.text else json.dumps(asdict(r), indent=2))
    elif args.command == 'export':
        from .hardware.export import export
        c = export(args.run, args.out, args.keep_members, args.combiner, args.winner)
        print(f'{args.out}: {len(c.members)} members, latency {c.latency} clocks. Next: lutens simulate {args.out}')
    elif args.command == 'simulate':
        from .hardware.export import simulate
        for path in args.circuits:
            r = simulate(path, data_path=args.data)
            n = r['checked']
            print(f'{path}: OK, {sum(r["inputs"].values()):,} inputs {r["inputs"]}, {n["member_codes"]:,} member codes, '
                  f'{n["table_entries"]:,} table entries, latency {n["latency_cycles"]} clocks')
    elif args.command == 'time':
        print(json.dumps(dict(benchmark(args, device), torch=provenance(device)['versions']['torch'])))


if __name__ == '__main__':
    main()
