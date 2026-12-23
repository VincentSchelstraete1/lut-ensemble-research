"""Draw the figures of section 8 of docs/RESULTS.md: pruning for all three architectures.

    uv run --no-project --with matplotlib --with scipy python docs/figures/architectures.py [EXPERIMENTS]

EXPERIMENTS holds one folder per scored ensemble, MODEL-n{4,8,16}-SEED and MODEL-n16-exhaustive-SEED, default
runs/experiments. The style comes from make.py.
"""
import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

ARGUMENTS, sys.argv = sys.argv[1:], sys.argv[:1]   # make.py reads its own argument
from make import COLORS, HERE, LINES, MARKERS, NAMES, SEEDS, MultipleLocator, NullLocator, plt   # noqa: E402

EXPERIMENTS = Path(ARGUMENTS[0]) if ARGUMENTS else HERE.parents[1] / 'runs/experiments'
MODELS = {'neuralut-xs': 'NeuraLUT-XS', 'logicnets-s': 'LogicNet-S', 'polylut-xxs': 'PolyLUT-XXS'}
COLORS = COLORS | dict(forward='#CC79A7', diversity='#56B4E9')
MARKERS = MARKERS | dict(forward='v')
LINES = LINES | dict(forward=(0, (5, 1, 1, 1, 1, 1)))
NAMES = NAMES | dict(forward='Forward', diversity='Diversity', exhaustive='Exhaustive')


def explored():
    """(model, method, members) -> one explore accuracy per seed. Random is averaged over its choices first."""
    out = defaultdict(list)
    for model in MODELS:
        for seed in SEEDS:
            found = defaultdict(list)
            for run in ('n4', 'n8', 'n16', 'n16-exhaustive'):
                path = EXPERIMENTS / f'{model}-{run}-{seed}/exploration.json'
                for r in json.loads(path.read_text())['results']:
                    method = r['selector'].split(':')[0]
                    if run != 'n16-exhaustive' or method == 'exhaustive':
                        found['direct' if method == 'unpruned' else method, r['keep']].append(r['metrics']['tie_split_accuracy_pct'])
            for (method, keep), values in found.items():
                out[model, method, keep].append(st.mean(values))
    return out


def sizes(accuracy):
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.75), layout='constrained', sharey=True)
    methods = 'direct', 'forward', 'greedy', 'accuracy', 'random'
    for a, (model, title) in zip(axes, MODELS.items()):
        for i, m in enumerate(methods):
            y = [accuracy[model, m, 4], accuracy[model, m, 8], accuracy[model, 'direct', 16]]
            x = [4 * 2 ** ((i - 2) * .05), 8 * 2 ** ((i - 2) * .05), 16]   # shifted, so that error bars stay apart
            mean, sd = [st.mean(v) for v in y], [st.stdev(v) for v in y]
            style = dict(color=COLORS[m], marker=MARKERS[m], mfc='white' if m == 'random' else COLORS[m])
            a.plot(x, mean, color=COLORS[m], ls=LINES[m], zorder=3 if m == 'direct' else 2)
            last = 3 if m == 'direct' else 2   # the full ensemble is one shared point
            a.errorbar(x[:last], mean[:last], sd[:last], ls='none', capsize=2, elinewidth=.8, capthick=.8, zorder=4, **style)
            a.plot([], [], ls=LINES[m], label=NAMES[m], **style)
        a.set_xscale('log', base=2)
        a.set_xticks([4, 8, 16], ['4', '8', '16'])
        a.xaxis.set_minor_locator(NullLocator())
        a.yaxis.set_major_locator(MultipleLocator(5))
        a.set(xlim=(3.4, 18.6), ylim=(53, 75))
        a.set_title(title, fontsize=9)
    axes[0].set_ylabel('Accuracy (%)')
    axes[1].set_xlabel('Members in the ensemble')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='outside lower center', ncols=5, frameon=False, handlelength=2.8)
    return fig


def seeds(accuracy):
    fig, axes = plt.subplots(2, 3, figsize=(6.8, 4.1), layout='constrained', sharex=True, sharey='row', height_ratios=[6, 7])
    for row, n in zip(axes, (8, 4)):
        methods = [m for m in ('random', 'diversity', 'accuracy', 'greedy', 'forward', 'exhaustive', 'direct')
                   if accuracy.get((next(iter(MODELS)), m, n))]   # exhaustive search only ran for 4 members
        for a, (model, title) in zip(row, MODELS.items()):
            direct = st.mean(accuracy[model, 'direct', n])
            a.axvline(direct, color='k', lw=.7, ls=(0, (4, 3)), zorder=0)
            for y, m in enumerate(methods):
                v = accuracy[model, m, n]
                mean = st.mean(v)
                a.plot([mean, direct], [y, y], color=COLORS[m], lw=.9, alpha=.5, zorder=1)
                a.plot(mean, y, marker='|', ms=11, mew=2, color=COLORS[m], zorder=3)
                a.plot(v, [y] * len(v), ls='none', marker='o', ms=3, mfc='white', mew=.8, color=COLORS[m], zorder=4)
                a.text(74.2, y, f'{mean:.1f}' if m == 'direct' else f'\u2212{direct - mean:.1f}', va='center', fontsize=7.5)
            a.set_yticks(range(len(methods)), [NAMES[m] for m in methods])
            a.tick_params(axis='y', length=0)
            a.set(ylim=(-.6, len(methods) - .4), xlim=(52, 79.5))
            a.set_xticks([55, 60, 65, 70])
            if n == 8:
                a.set_title(title, fontsize=9)
        row[0].set_ylabel(f'Keeping {n} of 16')
    axes[1][1].set_xlabel('Accuracy (%)')
    return fig


if __name__ == '__main__':
    found = explored()
    for name, draw in (('architectures', sizes), ('architectures-seeds', seeds)):
        draw(found).savefig(HERE / f'{name}.svg', metadata={'Date': None})
