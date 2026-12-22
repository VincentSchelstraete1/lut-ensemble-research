"""Statistics over training seeds. Standard library only, because the dashboard uses it too.

The unit is one training seed. Rows of the dataset are not independent repeats of an experiment, and
neither are 32 random subsets of one trained ensemble, so subsets are averaged per seed first.

With few seeds the honest answer is usually "exploratory". The exact sign-flip test can never go below
2 / 2^n: 0.25 for three seeds, 0.031 for six.
"""
import math
from collections import defaultdict
from itertools import product

ALPHA = 0.05
EXACT_LIMIT = 16   # 2^16 sign patterns
CONTROLS = ('random', 'direct', 'unpruned')


def t_inside(t, df):
    """P(|T| < t) for Student's t with a whole number of degrees of freedom."""
    a = math.atan(t / math.sqrt(df))
    s, c = math.sin(a), math.cos(a)
    term = total = c if df % 2 else 1.
    for k in range(3 if df % 2 else 2, df - 1, 2):
        term *= c * c * (k - 1) / k
        total += term
    if df % 2:
        return 2 / math.pi * (a + (s * total if df > 1 else 0))
    return s * total


def t_quantile(df, level=1 - ALPHA):
    low, high = 0., 1e4
    for _ in range(100):
        mid = (low + high) / 2
        low, high = (mid, high) if t_inside(mid, df) < level else (low, mid)
    return high


def describe(values):
    """Mean, sample SD and 95% t-interval of the mean. Spread is None for one value, never 0."""
    v = list(values)
    if not v:
        return None
    n, mean = len(v), math.fsum(v) / len(v)
    out = dict(n=n, mean=mean, sd=None, low=None, high=None)
    if n > 1:
        out['sd'] = math.sqrt(math.fsum((x - mean) ** 2 for x in v) / (n - 1))
        half = t_quantile(n - 1) * out['sd'] / math.sqrt(n)
        out.update(low=mean - half, high=mean + half)
    return out


def sign_flip(differences):
    """Exact two-sided p: how often random signs give a mean at least this far from zero."""
    d = list(differences)
    if not 1 < len(d) <= EXACT_LIMIT:
        return None
    seen, slack = abs(math.fsum(d)), 1e-9 * max(map(abs, d))
    hits = sum(abs(math.fsum(s * x for s, x in zip(signs, d))) >= seen - slack for signs in product((1, -1), repeat=len(d)))
    return hits / 2 ** len(d)


def paired(a, b):
    """a - b over the seeds that both have. `a` and `b` map a seed to one value."""
    seeds = sorted(set(a) & set(b))
    if not seeds:
        return None
    d = [a[s] - b[s] for s in seeds]
    out = dict(describe(d), seeds=seeds, wins=sum(x > 0 for x in d), p=sign_flip(d),
               smallest_p=2 / 2 ** len(d) if len(d) > 1 else None, effect=None)
    if len(d) > 2 and out['sd']:   # Hedges' correction for few pairs
        df = len(d) - 1
        out['effect'] = out['mean'] / out['sd'] * math.exp(math.lgamma(df / 2) - math.lgamma((df - 1) / 2)) / math.sqrt(df / 2)
    return out


def holm(ps):
    """Holm's adjustment for looking at several comparisons at once. None stays None."""
    known = sorted((p, i) for i, p in enumerate(ps) if p is not None)
    out, largest = [None] * len(ps), 0.
    for rank, (p, i) in enumerate(known):
        largest = max(largest, min(1., p * (len(known) - rank)))
        out[i] = largest
    return out


def reading(c):
    """What a comparison allows one to say. Everything here rests on development rows."""
    if c['n'] < 2:
        return 'one seed'
    if c['smallest_p'] is not None and c['smallest_p'] > ALPHA:
        return 'exploratory'
    if c['p_adjusted'] is None or c['p_adjusted'] > ALPHA:
        return 'not shown'
    return 'supported'


def judge(comparisons):
    """Adjust the p-values of one family of comparisons and say how to read each."""
    for c, p in zip(comparisons, holm([c['p'] for c in comparisons])):
        c['p_adjusted'] = p
        c['reading'] = reading(c)
    return comparisons


def average(rows, key):
    values = [r[key] for r in rows]
    return None if None in values else math.fsum(values) / len(values)


def pruning_across_seeds(rows):
    """Compare pruning strategies over training seeds.

    One row per measured choice: group, seed (of the training run), method, keep, accuracy, luts. Methods
    'unpruned' (the full ensemble) and 'direct' (trained at that size) are controls. Returns summaries and
    paired comparisons with every control at the same size.
    """
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r['accuracy'] is not None:
            cells[r['group'], r['method'], r['keep']][r['seed']].append(r)
    accuracy = {k: {s: average(v, 'accuracy') for s, v in by.items()} for k, by in cells.items()}
    luts = {k: {s: average(v, 'luts') for s, v in by.items()} for k, by in cells.items()}
    summaries, comparisons = [], []
    for group in dict.fromkeys(g for g, _, _ in cells):
        full = max((k for k in cells if k[0] == group and k[1] == 'unpruned'), key=lambda k: k[2], default=None)
        family = []
        for key in sorted(k for k in cells if k[0] == group):
            _, method, keep = key
            row = dict(group=group, method=method, keep=keep, seeds=sorted(accuracy[key]), retention=None, luts_saved=None,
                       **describe(accuracy[key].values()))
            if full and key != full:
                both = sorted(set(accuracy[key]) & set(accuracy[full]))
                if both:
                    row['retention'] = describe(100 * accuracy[key][s] / accuracy[full][s] for s in both)
                    saved = [100 * (1 - luts[key][s] / luts[full][s]) for s in both if luts[key][s] is not None and luts[full][s]]
                    row['luts_saved'] = describe(saved) if len(saved) == len(both) else None
            summaries.append(row)
            if method in CONTROLS:
                continue
            for control in CONTROLS:
                other = full if control == 'unpruned' else (group, control, keep)
                c = paired(accuracy[key], accuracy[other]) if other in accuracy else None
                if c:
                    family.append(dict(group=group, method=method, keep=keep, against=control, **c))
        comparisons += judge(family)
    return dict(summaries=summaries, comparisons=comparisons)


def group_name(model, size, context):
    return f'{model}, {size} members, {context}'


def across_experiments(experiments):
    """pruning_across_seeds for whole experiments: dicts with pool, context and results.

    `pool` lists (model, training seed) per member and `context` names what must be equal to compare, such as
    the budget and the rows. A pool of several checkpoints has no single seed and is left out. The full
    ensemble of a smaller experiment is the directly trained control of a larger one.
    """
    rows, sizes = [], defaultdict(set)
    known = [(e, *e['pool'][0], len(e['pool'])) for e in experiments if len(set(e['pool'])) == 1 and None not in e['pool'][0]]
    for e, model, _, size in known:
        sizes[model, e['context']].add(size)
    for e, model, seed, size in known:
        def add(size, r, method):
            rows.append(dict(r, group=group_name(model, size, e['context']), seed=seed, method=method))
        for r in e['results']:
            add(size, r, r['method'])
            if r['method'] == 'unpruned':
                for larger in sizes[model, e['context']]:
                    if larger > size:
                        add(larger, r, 'direct')
    return pruning_across_seeds(rows)


def sizes_across_seeds(rows):
    """Compare each ensemble size with the next smaller one. Rows: group, members, seed, accuracy."""
    table = defaultdict(dict)
    for r in rows:
        if r['accuracy'] is not None:
            table[r['group'], r['members']][r['seed']] = r['accuracy']
    summaries = [dict(group=g, members=n, seeds=sorted(v), **describe(v.values())) for (g, n), v in sorted(table.items())]
    comparisons = []
    for group in dict.fromkeys(s['group'] for s in summaries):
        sizes = [s['members'] for s in summaries if s['group'] == group]
        family = [dict(group=group, members=n, against=m, **c) for m, n in zip(sizes, sizes[1:])
                  if (c := paired(table[group, n], table[group, m]))]
        comparisons += judge(family)
    return dict(summaries=summaries, comparisons=comparisons)
