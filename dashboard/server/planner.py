"""Plans of `lutens queue` with the state of every run, taken from the run folders.

A planned run is matched by its own folder first. Otherwise a finished or active run with equal settings
anywhere in the shown folders is pointed out, so that nobody trains it twice. Such a match compares the
model, layout, size, seed, budget and dataset, not the code.
"""
import shlex
import sys
from pathlib import Path

# The parts of lutens used here need no training packages, so they also work without installing it.
sys.path.append(str(Path(__file__).resolve().parents[2] / 'src'))
try:
    from lutens import plan
except ImportError:   # no YAML package: the dashboard was started outside the environment
    plan = None

STOPPED = ('stalled', 'failed')
DATASET = 'jsc-cernbox'   # every plan trains on it, and all versions of its split share the training rows


def settings(r):
    return (r['model'], r['layout'], r['members'], r['seed'], r['epochs_planned'], r['training'].get('aggregation') or 'sum', r['smoke'])


def steps(run, index):
    """Which later steps exist for a finished run. Linked by checkpoint hash."""
    sha = run.get('checkpoint_sha256')
    mine = [p for p in index['pruning'] if not p['withheld'] and sha and p['checkpoints'] == [sha]]
    return dict(analyzed=any(a['checkpoints'] == [sha] for a in index['analyses']) if sha else False, selected=bool(mine),
                explored=any(p['explored'] for p in mine))


def next_command(run, name, after, blocked):
    """The next mechanical step of a started run. Which members to keep is a decision, so it is not suggested."""
    if run is None or blocked:
        return None
    if run['status'] in STOPPED and not run['legacy']:
        return shlex.join(['lutens', 'resume', run['path']])
    if after and not after['analyzed'] and run['members'] > 1:
        return shlex.join(['lutens', 'analyze', run['path'], *(['--smoke'] if run['smoke'] else []), '--out', f'runs/analysis/{name}'])
    return None


def load(repo, index):
    """(plans, note). Nothing is written: starting and changing plans happens on the command line."""
    files = sorted((repo / 'plans').glob('*.yml'))
    if not files:
        return [], None
    if plan is None:
        return [], 'Plans need the project environment. Start the dashboard with: lutens dashboard'
    models = {b['file']: b for b in index['baselines']}
    readable = [r for r in index['runs'] if r['status'] != 'unreadable']
    by_path = {str(Path(r['path']).resolve()): r for r in readable}
    by_settings = {}
    for wanted in ('complete', 'running'):
        for r in readable:
            if r['status'] == wanted and (r['protocol'] or '').startswith(DATASET):
                by_settings.setdefault(settings(r), r)
    out = []
    for path in files:
        try:
            p = plan.read(path)
            items = []
            for r in plan.runs(p):
                folder = repo / p['out'] / r['name']
                b = models.get(r['config'], {})
                wanted = (b.get('name'), p['layout'], r['members'], r['seed'], p['epochs'], p['aggregation'], p['smoke'])
                own = by_path.get(str(folder.resolve()))
                blocked = own is not None and settings(own) != wanted
                same = None if own else by_settings.get(wanted)
                run = own or same
                target = f'{p["out"]}/{r["name"]}'
                after = steps(run, index) if run and run['status'] == 'complete' else None
                items.append(dict(
                    name=r['name'], model=b.get('name') or r['config'], architecture=b.get('architecture'), members=r['members'],
                    seed=r['seed'], run=run and run['id'], status='blocked' if blocked else own['status'] if own else 'planned',
                    elsewhere=same and same['status'], epochs_done=run['epochs_done'] if run else 0,
                    resumed=run['resumed'] if run else 0, dirty=run['provenance'].get('dirty') if run else None,
                    commit=run['provenance'].get('commit') if run else None,
                    steps=after, next=next_command(run, r['name'], after, blocked),
                    command=shlex.join(['lutens', 'train', *plan.options(p, r), '--out', target])))
            out.append(dict(id=path.stem, file=str(path.relative_to(repo)), out=p['out'], epochs=p['epochs'], smoke=p['smoke'],
                            layout=p['layout'], aggregation=p['aggregation'], items=items,
                            **{k: str(p[k]).strip() if p.get(k) else None for k in sorted(plan.TEXTS)}))
        except (ValueError, TypeError, AttributeError, OSError, plan.yaml.YAMLError) as e:
            index['problems'].append(dict(file=str(path), message=f'{type(e).__name__}: {e}'))
    return out, None
