"""Draw the extra figures of docs/RESULTS.md from result files. The style comes from make.py.

    uv run --no-project --with matplotlib --with scipy python docs/figures/results.py CPU GPU LONG

CPU   folder with the NeuraLUT-XS baselines xsN-SEED trained on the Mac
GPU   runs folder with baseline/neuralut-xs-nN-sSEED and convergence/{logicnets-s,polylut-xxs}-n4
LONG  the 300-epoch NeuraLUT-XS run with 4 members
"""
import json
import statistics as st
import sys
from pathlib import Path

from matplotlib.ticker import NullLocator

CPU, GPU, LONG = map(Path, sys.argv[1:4])
sys.argv = sys.argv[:1]   # make.py reads its own argument
from make import HERE, SEEDS, MultipleLocator, plt   # noqa: E402

SIZES = 1, 4, 8, 16


def accuracies(folder):
    """Validation accuracy after every epoch. The Mac baselines come from study.py, which calls it `validation`."""
    rows = [json.loads(line) for line in (folder / 'epochs.jsonl').read_text().splitlines()]
    return [r.get('checkpoint', r.get('validation'))['tie_split_accuracy_pct'] for r in rows]


def size():
    fig, a = plt.subplots(figsize=(4.2, 2.7), layout='constrained')
    for shift, name, style, folder in ((-1, 'Apple M4 Pro (CPU)', dict(color='k', marker='o', ls='-'), lambda n, s: CPU / f'xs{n}-{s}'),
                                       (1, 'RTX 3090 (GPU)', dict(color='#0072B2', marker='s', ls='--'),
                                        lambda n, s: GPU / f'baseline/neuralut-xs-n{n}-s{s}')):
        y = [[max(accuracies(folder(n, s))) for s in SEEDS] for n in SIZES]
        a.errorbar([n * 2 ** (shift * .03) for n in SIZES], [st.mean(v) for v in y], [st.stdev(v) for v in y], capsize=2.2,
                   elinewidth=.8, capthick=.8, label=name, **style)
    a.set_xscale('log', base=2)
    a.set_xticks(SIZES, [str(n) for n in SIZES])
    a.xaxis.set_minor_locator(NullLocator())
    a.yaxis.set_major_locator(MultipleLocator(2))
    a.set(ylim=(64, 74), xlabel='Members in the ensemble', ylabel='Validation accuracy (%)')
    a.legend(frameon=False, loc='lower right')
    return fig


def convergence():
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3), layout='constrained', sharey=True)
    for a, name, folder in zip(axes, ('NeuraLUT-XS', 'LogicNet-S', 'PolyLUT-XXS'),
                               (LONG, GPU / 'convergence/logicnets-s-n4', GPU / 'convergence/polylut-xxs-n4')):
        y = accuracies(folder)
        best = [max(y[:i + 1]) for i in range(len(y))]
        a.plot(range(1, len(y) + 1), y, color='#9A9A9A', lw=.5, label='each epoch')
        a.plot(range(1, len(y) + 1), best, color='k', label='best so far')
        for end in (100, 200):
            a.axvline(end, color='k', lw=.5, ls=(0, (1, 2.5)))
        a.set_title(name, fontsize=9)
        a.xaxis.set_major_locator(MultipleLocator(100))
        a.set(xlim=(0, 300), ylim=(64, 73), xlabel='Epoch')
    axes[0].set_ylabel('Validation accuracy (%)')
    axes[2].legend(loc='lower right', framealpha=1, edgecolor='none')
    return fig


if __name__ == '__main__':
    for draw in (size, convergence):
        draw().savefig(HERE / f'{draw.__name__}.svg', metadata={'Date': None})
