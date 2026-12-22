"""Comparisons over training seeds. All calculations are in lutens/stats.py, which the command line uses too."""
from collections import defaultdict

from . import planner  # noqa: F401 (makes lutens importable)
from lutens import stats   # standard library only


def load(index):
    cohort = {r['id']: r['cohort'] for r in index['runs'] if r['status'] != 'unreadable'}
    experiments = []
    for p in index['pruning']:
        # The budget of a pool is known only through its run.
        if p['withheld'] or not p['explored'] or len(p['runs']) != 1 or len(p['checkpoints']) != 1:
            continue
        # The comparable group keeps training rows, budget and recipe apart.
        context = '|'.join(map(str, (cohort[p['runs'][0]], p['protocol'], p['combiner'], p['explore_rows'])))
        p['seed_group'] = stats.group_name(p['pool'][0]['model'], len(p['pool']), context)
        experiments.append(dict(
            pool=[(m['model'], m['seed']) for m in p['pool']], context=context,
            results=[dict(method=r['selector'], keep=r['keep'], accuracy=r['explore'] and r['explore']['accuracy'], luts=r['luts'])
                     for r in p['results'] if r['selector'] != 'every subset']))
    pruning = stats.across_experiments(experiments)

    newest = {}
    for r in index['runs']:   # repeats of a seed are not independent, so only the newest counts
        if r['status'] == 'complete' and r['best'] and r['best']['accuracy'] is not None:
            key = r['cohort'], r['variant'], r['members'], r['seed']
            if key not in newest or r['updated_at'] > newest[key]['updated_at']:
                newest[key] = r
    groups = defaultdict(list)
    for (cohort, variant, n, seed), r in newest.items():
        groups[cohort].append(dict(group=f'{r["model"]}|{variant}', members=n, seed=seed, accuracy=r['best']['accuracy']))
    return dict(pruning=pruning, sizes={cohort: stats.sizes_across_seeds(rows) for cohort, rows in groups.items()})
