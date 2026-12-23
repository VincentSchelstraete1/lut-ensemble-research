"""Draw the README figures from result files.

    uv run --no-project --with matplotlib python docs/figures/make.py [RUNS]

RUNS is a runs folder with experiments/xs{4,8,16}-SEED, exhaustive/xs16-SEED and finetune/{greedy,direct}-SEED,
default runs/.
matplotlib is only needed here, so it is not part of the project environment.
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

HERE = Path(__file__).resolve().parent
RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / 'runs'
SEEDS = 1101, 1102, 1103
COLORS = dict(direct='k', greedy='#0072B2', accuracy='#D55E00', random='#7A7A7A', exhaustive='#009E73')
MARKERS = dict(direct='o', greedy='s')
LINES = dict(direct='-', greedy='--')
NAMES = dict(direct='Trained directly', exhaustive='Exhaustive search', greedy='Greedy', accuracy='Accuracy', random='Random')
plt.rcParams.update({
    'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': 9, 'axes.labelsize': 9,
    'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.linewidth': .6,
    'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
    'xtick.major.width': .6, 'ytick.major.width': .6, 'lines.linewidth': 1.1, 'lines.markersize': 4.5,
    'svg.fonttype': 'path', 'svg.hashsalt': 'lutens'})


def explored():
    """(trained members, method, kept) -> one explore accuracy per seed. Random is averaged over its subsets first."""
    out = defaultdict(list)
    for n in (4, 8, 16):
        for seed in SEEDS:
            found = defaultdict(list)
            path = RUNS / f'experiments/xs{n}-{seed}/exploration.json'
            for r in json.loads(path.read_text())['results']:
                found[r['selector'].split(':')[0], r['keep']].append(r['metrics']['tie_split_accuracy_pct'])
            for (method, keep), values in found.items():
                out[n, method, keep].append(st.mean(values))
    for seed in SEEDS:
        path = RUNS / f'exhaustive/xs16-{seed}/exploration.json'
        out[16, 'exhaustive', 4] += [r['metrics']['tie_split_accuracy_pct'] for r in json.loads(path.read_text())['results']
                                     if r['selector'] == 'exhaustive']
    return out


def retrained(run):
    """Per seed: validation accuracy before the extra training and after each epoch of it."""
    out = []
    for seed in SEEDS:
        folder = RUNS / f'finetune/{run}-{seed}'
        start = json.loads((folder / 'run.json').read_text())['start_checkpoint']
        rows = [json.loads(line)['checkpoint'] for line in (folder / 'epochs.jsonl').read_text().splitlines()]
        out.append([r['tie_split_accuracy_pct'] for r in (start, *rows)])
    return out


def marker(method):
    return dict(color=COLORS[method], marker=MARKERS[method])


def pruning(accuracy):
    fig, axes = plt.subplots(2, 1, figsize=(5.2, 3.7), layout='constrained', sharex=True, height_ratios=[4, 5])
    for a, n in zip(axes, (8, 4)):
        found = {m: accuracy[n, 'unpruned', n] if m == 'direct' else accuracy[16, m, n] for m in reversed(NAMES)}
        found = {m: v for m, v in found.items() if v}   # exhaustive search only ran for 4 members
        direct = st.mean(found['direct'])
        a.axvline(direct, color='k', lw=.7, ls=(0, (4, 3)), zorder=0)
        for y, (m, v) in enumerate(found.items()):
            mean = st.mean(v)
            a.plot([mean, direct], [y, y], color=COLORS[m], lw=.9, alpha=.5, zorder=1)
            a.plot(mean, y, marker='|', ms=13, mew=2.2, color=COLORS[m], zorder=3)
            a.plot(v, [y] * len(v), ls='none', marker='o', ms=3.2, mfc='white', mew=.8, color=COLORS[m], zorder=4)
            a.text(74, y, f'{mean:.1f}%' + ('' if m == 'direct' else f'  (\u2212{direct - mean:.1f})'), va='center', fontsize=8)
        a.set_yticks(range(len(found)), [NAMES[m] for m in found])
        a.tick_params(axis='y', length=0)
        a.set(ylim=(-.6, len(found) - .4), xlim=(54, 73.4))
        a.set_title(f'Keeping {n} of 16 members', loc='left', fontsize=9)
    axes[1].xaxis.set_major_locator(MultipleLocator(5))
    axes[1].set_xlabel('Accuracy (%)')
    return fig


def recovery(greedy, direct):
    """(a) Before and after the extra training. (b) Distance to the directly trained ensembles as they were."""
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.9), layout='constrained', width_ratios=[1.25, 1])
    for runs, m, name, shift in ((greedy, 'greedy', 'Pruned from 16 (greedy)', .13), (direct, 'direct', 'Trained directly', -.13)):
        ends = [(r[0], max(r[1:])) for r in runs]
        for r in ends:
            a.plot([0, 1], r, color=COLORS[m], lw=.6, alpha=.45)
        before, after = map(st.mean, zip(*ends))
        a.plot([0, 1], [before, after], color=COLORS[m], marker='o', lw=1.6, label=name)
        a.text(-.06, before, f'{before:.1f}%', ha='right', va='center', color=COLORS[m], fontsize=8)
        a.text(1.06, after + shift, f'{after:.1f}%', va='center', color=COLORS[m], fontsize=8)
    a.set_xticks([0, 1], ['Before', 'After 20 epochs'])
    a.yaxis.set_major_locator(MultipleLocator(1))
    a.set(xlim=(-.38, 1.38), ylim=(64.5, 72), ylabel='Validation accuracy (%)')
    a.legend(frameon=False, loc='lower right')

    for x, (end, alpha) in enumerate(((lambda r: r[0], .35), (lambda r: max(r[1:]), 1))):
        gap = [end(g) - d[0] for g, d in zip(greedy, direct)]
        b.bar(x, st.mean(gap), width=.5, color=COLORS['greedy'], alpha=alpha)
        b.plot([x - .1, x, x + .1], gap, ls='none', marker='o', ms=3.5, mfc='white', color='k', mew=.8)
        b.text(x + .31, st.mean(gap), f'{st.mean(gap):+.1f}'.replace('-', '\u2212'), va='center')
    b.axhline(0, color='k', lw=.7)
    b.set_xticks([0, 1], ['Pruned', 'Pruned, retrained'])
    b.yaxis.set_major_locator(MultipleLocator(1))
    b.set(xlim=(-.6, 1.7), ylim=(-6.2, 1.4), ylabel='Points from trained directly')
    for axes, name in ((a, '(a)'), (b, '(b)')):
        axes.set_title(name, loc='left', fontsize=9)
    return fig


def retraining(greedy, direct):
    fig, a = plt.subplots(figsize=(4.2, 2.7), layout='constrained')
    for runs, m, name in ((greedy, 'greedy', 'Pruned from 16 (greedy)'), (direct, 'direct', 'Trained directly')):
        for r in runs:
            a.plot(range(len(r)), r, color=COLORS[m], lw=.5, alpha=.55)
        a.plot(range(len(runs[0])), [st.mean(v) for v in zip(*runs)], ls=LINES[m], ms=3, label=name, **marker(m))
    a.xaxis.set_major_locator(MultipleLocator(5))
    a.yaxis.set_major_locator(MultipleLocator(1))
    a.set(xlim=(-.6, 20.6), ylim=(64.5, 72), xlabel='Additional training epochs', ylabel='Validation accuracy (%)')
    a.legend(frameon=False, loc='lower right')
    return fig


if __name__ == '__main__':
    runs = retrained('greedy'), retrained('direct')
    for name, fig in (('pruning', pruning(explored())), ('recovery', recovery(*runs)), ('retraining', retraining(*runs))):
        fig.savefig(HERE / f'{name}.svg', metadata={'Date': None})
