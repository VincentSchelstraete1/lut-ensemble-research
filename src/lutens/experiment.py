"""Pruning experiments: choose and freeze on `select`, fit on `combine`, measure once on `explore`.

An experiment directory holds:
  selection.json    pool, choices, fitted combiner parameters, their select-role metrics
  selection.sha256  lock on that file
  exploration.json  metrics of the frozen choices on the explore role
"""
import hashlib
import json
import time
from pathlib import Path

import torch

from .combine import combiner as get_combiner
from .combine import one_scale
from .device import provenance
from .hardware.estimate import estimate, member_costs
from .metrics import measure
from .models.ensemble import isolated_rng
from .runs import open_run
from .scores import extract, pool
from .select import Problem, choose
from .train import dump

PROTOCOL = 'jsc-cernbox-v2'


def load_pool(runs, role, smoke, **where):
    return pool([extract(r, PROTOCOL, role, smoke, **where) for r in runs])


def estimators(runs, combiner):
    """(LUTs per member, function giving a pruned circuit's LUTs or None). CPU only."""
    with isolated_rng():
        models = [r.model() for r in runs]
    costs = [c for m in models for c in member_costs(m)]

    def circuit(positions):
        # Members of different checkpoints need separate input encoders and output alignment.
        # No such circuit exists yet, so its cost is unknown rather than a sum of parts.
        return estimate(models[0], positions, combiner).luts if len(models) == 1 else None

    return costs, circuit


def evaluate_choice(s, choice, name):
    part = s.subset(s.positions(choice['members']))
    c = get_combiner(name)
    logits = c.combine(part.scores, choice['params'], part.members)
    codes = part.codes.sum(1) if c.sums_codes and one_scale(part.members) else None
    return measure(logits, part.labels, codes)


def select(out, run_paths, keep, selectors, combiner='sum', select_with='sum', smoke=False, **where):
    """Freeze every (selector, k) choice. The unpruned pool is always included as a control.

    `combiner` is the one evaluated. `select_with` is what selectors optimize. They differ when the
    evaluated combiner has fitted parameters, because the select role must not fit it.
    """
    out = Path(out)
    start = time.monotonic()
    runs = [open_run(p) for p in run_paths]
    final = get_combiner(combiner)
    s = load_pool(runs, 'select', smoke, **where)
    costs, circuit = estimators(runs, combiner)
    problem = Problem(s.scores, s.codes, s.labels, s.members, get_combiner(select_with), costs, circuit)
    wanted = [('unpruned', len(s.members))]
    wanted += [(name, k) for k in keep for name in selectors if k < len(s.members)]
    fit_rows = load_pool(runs, 'combine', smoke, **where) if final.fit else None
    choices = []
    for name, k in wanted:
        chosen = list(range(k)) if name == 'unpruned' else choose(name, problem, k)
        choice = dict(selector=name, keep=k, members=[s.ids[i] for i in chosen], params=None,
                      estimated_circuit_luts=circuit(chosen))
        if final.fit:
            part = fit_rows.subset(fit_rows.positions(choice['members']))
            choice['params'] = final.fit(part.scores, part.labels, part.members)
        choice['select_metrics'] = evaluate_choice(s, choice, combiner)
        choices.append(choice)
    out.mkdir(parents=True, exist_ok=False)
    dump(out / 'selection.json', dict(
        kind='lutens-selection', protocol=PROTOCOL, smoke=smoke, combiner=combiner, select_with=select_with,
        runs=[dict(path=str(r.path.resolve()), sha256=r.checkpoint_sha256, label=r.label, legacy=r.legacy)
              for r in runs],
        pool=s.members, member_luts=costs, select_scores=s.digest(),
        combine_scores=fit_rows.digest() if fit_rows else None, choices=choices,
        seconds=time.monotonic() - start, **provenance(where.get('device', 'cpu'))))
    (out / 'selection.sha256').write_text(hashlib.sha256((out / 'selection.json').read_bytes()).hexdigest() + '\n')
    return choices


def frozen(out):
    payload = (Path(out) / 'selection.json').read_bytes()
    lock = (Path(out) / 'selection.sha256').read_text().strip()
    if hashlib.sha256(payload).hexdigest() != lock:
        raise ValueError(f'{out}/selection.json changed after it was frozen')
    return json.loads(payload), lock


def explore(out, **where):
    """Measure the frozen choices. A repeat must reproduce the stored result exactly."""
    out = Path(out)
    f, lock = frozen(out)
    runs = [open_run(r['path']) for r in f['runs']]
    if [r.checkpoint_sha256 for r in runs] != [r['sha256'] for r in f['runs']]:
        raise ValueError('A checkpoint changed after selection')
    s = load_pool(runs, 'explore', f['smoke'], **where)
    results = [dict(selector=c['selector'], keep=c['keep'], members=c['members'],
                    estimated_circuit_luts=c['estimated_circuit_luts'],
                    metrics=evaluate_choice(s, c, f['combiner'])) for c in f['choices']]
    target = out / 'exploration.json'
    if target.exists():
        if json.loads(target.read_text())['results'] != json.loads(json.dumps(results)):
            raise ValueError('Recomputed results differ from exploration.json')
    else:
        dump(target, dict(kind='lutens-exploration', protocol=PROTOCOL, smoke=f['smoke'], role='explore',
                          selection_sha256=lock, combiner=f['combiner'], explore_scores=s.digest(),
                          results=results, **provenance(where.get('device', 'cpu'))))
    return results


def explored(outs):
    for out in map(Path, outs):
        f, lock = frozen(out)
        e = json.loads((out / 'exploration.json').read_text())
        if e['selection_sha256'] != lock:
            raise ValueError(f'{out}: exploration belongs to another selection')
        yield out, f, e


def report_seeds(outs):
    """Strategies against their controls, paired by training seed. See stats.py."""
    import pandas as pd

    from .stats import across_experiments
    listed = []
    for out, f, e in explored(outs):
        budgets = {open_run(r['path']).config['training']['epochs'] for r in f['runs']}
        listed.append(dict(
            pool=[(m['model'], m['seed']) for m in f['pool']],
            context=f'{"/".join(map(str, sorted(budgets)))} epochs, {f["combiner"]}, {e["results"][0]["metrics"]["rows"]} explore rows'
                    + (', smoke' if f['smoke'] else ''),
            results=[dict(method=r['selector'].split(':')[0], keep=r['keep'], luts=r['estimated_circuit_luts'],
                          accuracy=r['metrics']['tie_split_accuracy_pct']) for r in e['results']]))
    columns = ['group', 'method', 'keep', 'against', 'n', 'mean', 'low', 'high', 'p', 'p_adjusted', 'reading']
    return pd.DataFrame(across_experiments(listed)['comparisons'], columns=columns).rename(
        columns=dict(mean='points', p_adjusted='p_holm'))


def report(outs):
    """One table row per frozen choice, over any number of experiments. Random seeds are averaged."""
    import pandas as pd

    rows = []
    for out, f, e in explored(outs):
        for r in e['results']:
            rows.append(dict(experiment=out.name, pool='+'.join(x['label'] for x in f['runs']), smoke=f['smoke'],
                             combiner=f['combiner'], selector=r['selector'].split(':')[0], keep=r['keep'],
                             accuracy_pct=r['metrics']['tie_split_accuracy_pct'], loss=r['metrics']['loss'],
                             est_luts=r['estimated_circuit_luts']))
    keys = ['experiment', 'pool', 'smoke', 'combiner', 'selector', 'keep']
    frame = pd.DataFrame(rows).astype(dict(est_luts='float'))
    return (frame.groupby(keys, sort=False)
            .agg(n=('loss', 'size'), accuracy_pct=('accuracy_pct', 'mean'), loss=('loss', 'mean'),
                 est_luts=('est_luts', lambda v: v.mean(skipna=False))).reset_index())
