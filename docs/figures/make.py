"""Draw the README figures from result files.

    uv run --no-project --with matplotlib --with scipy python docs/figures/make.py [RUNS]

RUNS is a runs folder with experiments/xs{4,8,16}-SEED, exhaustive/xs16-SEED and finetune/{greedy,direct}-1101,
default runs/.
matplotlib and scipy are only needed here, so they are not part of the project environment.
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, NullLocator
from scipy import stats

HERE = Path(__file__).resolve().parent
RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parents[1] / 'runs'
SEEDS = 1101, 1102, 1103
COLORS = dict(direct='k', greedy='#0072B2', accuracy='#D55E00', random='#7A7A7A', exhaustive='#009E73')
MARKERS = dict(direct='o', greedy='s', accuracy='^', random='D', exhaustive='v')
LINES = dict(direct='-', greedy='--', accuracy='-.', random=':')
NAMES = dict(direct='Trained directly', greedy='Greedy', accuracy='Accuracy', random='Random')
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


def curve(name):
    """Validation accuracy before fine-tuning and after each epoch."""
    folder = RUNS / f'finetune/{name}-1101'
    start = json.loads((folder / 'run.json').read_text())['start_checkpoint']
    rows = [json.loads(line)['checkpoint'] for line in (folder / 'epochs.jsonl').read_text().splitlines()]
    return [r['tie_split_accuracy_pct'] for r in (start, *rows)]


def marker(method):
    return dict(color=COLORS[method], marker=MARKERS[method], mfc='white' if method == 'random' else COLORS[method])


def pruning(accuracy):
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.6, 2.7), layout='constrained', width_ratios=[1.15, 1])
    for i, m in enumerate(NAMES):
        y = [accuracy[n, 'unpruned', n] if m == 'direct' else accuracy[16, m, n] for n in (4, 8)]
        y.append(accuracy[16, 'unpruned', 16])
        x = [4 * 2 ** ((i - 1.5) * .035), 8 * 2 ** ((i - 1.5) * .035), 16]   # shifted, so that error bars stay apart
        mean, sd = [st.mean(v) for v in y], [st.stdev(v) for v in y]
        a.plot(x, mean, color=COLORS[m], ls=LINES[m], zorder=3 if m == 'direct' else 2)
        last = 3 if m == 'direct' else 2   # the full ensemble is one shared point
        a.errorbar(x[:last], mean[:last], sd[:last], ls='none', capsize=2.2, elinewidth=.8, capthick=.8, zorder=4, **marker(m))
        a.plot([], [], ls=LINES[m], label=NAMES[m], **marker(m))
    a.set_xscale('log', base=2)
    a.set_xticks([4, 8, 16], ['4', '8', '16'])
    a.xaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_locator(MultipleLocator(5))
    a.set(xlim=(3.5, 18.3), ylim=(54, 75), xlabel='Members in the ensemble', ylabel='Accuracy (%)')
    a.legend(frameon=False, loc='lower right', handlelength=2.6)

    places = {(8, 'greedy'): 7.4, (8, 'accuracy'): 6.4, (8, 'random'): 5.4,
              (4, 'exhaustive'): 3.4, (4, 'greedy'): 2.4, (4, 'accuracy'): 1.4, (4, 'random'): .4}
    for (n, m), y in places.items():
        d = [p - q for p, q in zip(accuracy[16, m, n], accuracy[n, 'unpruned', n])]
        half = stats.t.ppf(.975, len(d) - 1) * st.stdev(d) / len(d) ** .5
        print(f'16 to {n}, {m}: {st.mean(d):.2f} +- {half:.2f} points against training directly')
        b.errorbar(st.mean(d), y, xerr=half, capsize=2.2, elinewidth=.9, capthick=.9, **marker(m))
    b.axvline(0, color='k', lw=.7, ls=(0, (4, 3)))
    b.set_yticks(list(places.values()), [NAMES.get(m, 'Exhaustive') for _, m in places])
    b.tick_params(axis='y', length=0)
    b.xaxis.set_major_locator(MultipleLocator(5))
    b.set(xlim=(-19, 3), ylim=(-.4, 9), xlabel='Difference from training directly (points)')
    for y, n in ((8.15, 8), (4.15, 4)):
        b.text(-18.4, y, f'16 to {n} members', fontsize=8, style='italic')
    for axes, name in ((a, '(a)'), (b, '(b)')):
        axes.set_title(name, loc='left', fontsize=9)
    return fig


def finetuning():
    fig, a = plt.subplots(figsize=(4.2, 2.7), layout='constrained')
    for run, name in (('greedy', 'Pruned from 16 (greedy)'), ('direct', 'Trained directly')):
        y = curve(run)
        a.plot(range(len(y)), y, ls=LINES[run], ms=3, label=name, **marker(run))
    a.axhline(curve('direct')[0], color='k', lw=.6, ls=(0, (1, 2.5)))
    a.xaxis.set_major_locator(MultipleLocator(5))
    a.yaxis.set_major_locator(MultipleLocator(1))
    a.set(xlim=(-.6, 20.6), ylim=(66.5, 72), xlabel='Additional training epochs', ylabel='Validation accuracy (%)')
    a.legend(frameon=False, loc='lower right')
    return fig


if __name__ == '__main__':
    for name, fig in (('pruning', pruning(explored())), ('finetuning', finetuning())):
        fig.savefig(HERE / f'{name}.svg', metadata={'Date': None})
