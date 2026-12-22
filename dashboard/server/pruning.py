"""Pruning experiments of `lutens select/explore` and `study.py select/explore`, in one shape.

Every number is copied from a saved file. Results on protected rows are withheld, and explore
results are shown only if they belong to the frozen selection next to them.
"""
import hashlib
from pathlib import Path

PROTECTED = {'reserve', 'final_test', 'final', 'test'}
METRICS = dict(accuracy='tie_split_accuracy_pct', accuracy_argmax='accuracy_pct', loss='loss', macro_auc='macro_auc')
EXHAUSTIVE_LIMIT = 400   # results listed per experiment for the exhaustive search


def metrics(m):
    return {k: m.get(name) for k, name in METRICS.items()} if m else None


def split_name(name):
    """'random:seed=3' and 'random-3' -> ('random', 3)."""
    for mark in (':seed=', '-'):
        head, found, tail = name.partition(mark)
        if found and tail.isdigit():
            return head, int(tail)
    return name, None


def load(reader, folder, exp_id, source):
    folder = Path(folder)
    s = reader.json(folder / 'selection.json')
    e = reader.json(folder / 'exploration.json')
    problems = []
    for role in {s.get('role'), (e or {}).get('role')} & PROTECTED:
        return dict(id=exp_id, source=source, folder=folder.name, smoke=bool(s.get('smoke')), withheld=True, pool=[],
                    results=[], problems=[f'Results on the protected role {role} are not shown'])
    digest = hashlib.sha256(reader.bytes(folder / 'selection.json')).hexdigest()
    lock = reader.bytes(folder / 'selection.sha256')
    if lock is not None and lock.decode().strip() != digest:
        problems.append('selection.json changed after it was frozen')
    if e and e.get('selection_sha256') != digest:
        problems.append('Explore results belong to another selection and are hidden')
        e = None
    build = current if s.get('kind') == 'lutens-selection' else legacy
    out = dict(id=exp_id, source=source, folder=folder.name, path=str(folder), smoke=bool(s.get('smoke')),
               withheld=False, explored=e is not None, problems=problems,
               updated_at=(folder / 'selection.json').stat().st_mtime,
               provenance={k: s.get(k) for k in ('commit', 'dirty', 'device', 'threads') if k in s})
    out.update(build(s, e))
    out['contribution'] = contribution(out)
    return out


def current(s, e):
    pool = s.get('pool') or []
    position = {m['id']: i for i, m in enumerate(pool)}
    luts = s.get('member_luts') or [None] * len(pool)
    explored = (e or {}).get('results') or [None] * len(s['choices'])
    results = []
    for c, r in zip(s['choices'], explored):
        name, seed = split_name(c['selector'])
        results.append(dict(selector=name, seed=seed, keep=c['keep'], members=[position[m] for m in c['members']],
                            select=metrics(c.get('select_metrics')), explore=metrics(r and r['metrics']),
                            luts=c.get('estimated_circuit_luts')))
    rows = [r['metrics'].get('rows') for r in explored if r]
    return dict(protocol=s.get('protocol'), combiner=s.get('combiner'), select_role='select',
                explore_rows=rows[0] if rows else None,
                checkpoints=[r['sha256'] for r in s.get('runs', [])], labels=[r['label'] for r in s.get('runs', [])],
                pool=[dict(architecture=m['architecture'], model=m['model'], index=m['index'], seed=m['seed'],
                           luts=l) for m, l in zip(pool, luts)],
                results=results)


def legacy(s, e):
    """study.py: subsets are keyed '0,2', and each method stores one subset per size."""
    seen, explored = s.get('metrics') or {}, (e or {}).get('metrics') or {}
    n = max((len(k.split(',')) for k in seen), default=0)
    results = []
    for path, subsets in (s.get('paths') or {}).items():
        name, seed = split_name(path)
        for ids in subsets[:EXHAUSTIVE_LIMIT] if name == 'exhaustive' else subsets:
            key = ','.join(map(str, sorted(ids)))
            if len(ids) == n and name != 'exhaustive':
                continue   # keeping everything is not a choice
            results.append(dict(selector='every subset' if name == 'exhaustive' else name, seed=seed, keep=len(ids),
                                members=sorted(ids), select=metrics(seen.get(key)),
                                explore=metrics(explored.get(key)), luts=None))
    full = ','.join(map(str, range(n)))
    if full in seen:
        results.insert(0, dict(selector='unpruned', seed=None, keep=n, members=list(range(n)),
                               select=metrics(seen[full]), explore=metrics(explored.get(full)), luts=None))
    return dict(protocol=None, combiner='sum', select_role=s.get('role'),
                explore_rows=((e or {}).get('rows') or {}).get('n'),
                checkpoints=[s.get('checkpoint_sha256')], labels=[],
                pool=[dict(architecture=None, model=None, index=i, seed=None, luts=None) for i in range(n)],
                results=results)


def contribution(experiment):
    """Per member, differences between saved subset results on the selection rows. None where not saved.

    solo: accuracy of the member alone. loss_without: how much the loss of the full sum rises
    when only this member is removed.
    """
    saved = {tuple(sorted(r['members'])): r['select'] for r in experiment['results'] if r['select']}
    everyone = tuple(range(len(experiment['pool'])))
    full = saved.get(everyone)
    out = []
    for i in everyone:
        alone, rest = saved.get((i,)), saved.get(tuple(j for j in everyone if j != i))
        out.append(dict(member=i, solo=alone['accuracy'] if alone else None,
                        loss_without=rest['loss'] - full['loss'] if rest and full and len(everyone) > 1 else None))
    return out
