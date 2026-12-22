"""Everything the pages need, gathered from the experiment folders."""
import time
from pathlib import Path

from . import analyses, extras, planner, pruning, runs, seeds
from .files import Reader, find, is_hardware

REPO = Path(__file__).resolve().parents[2]


class Library:
    def __init__(self, sources, repo=REPO):
        """`sources`: {name: runs folder}."""
        self.sources = {name: Path(p) for name, p in sources.items()}
        self.repo = Path(repo)
        self.reader = Reader()

    def identify(self, source, folder):
        return '~'.join((source, *Path(folder).relative_to(self.sources[source]).parts))

    def folder(self, run_id):
        """The run directory of an id, found by scanning, so an id can never address another path."""
        source = run_id.split('~')[0]
        if source in self.sources:
            for path in find(self.sources[source]):
                if path.name == 'run.json' and self.identify(source, path.parent) == run_id:
                    return path.parent
        return None

    def index(self, now=None):
        now = now or time.time()
        out = dict(sources=[], runs=[], pruning=[], hardware=[], plans=[], problems=[], analyses=[])
        plans, reports = [], []
        for name, root in self.sources.items():
            out['sources'].append(dict(name=name, path=str(root), exists=root.is_dir()))
            for path in find(root) if root.is_dir() else ():
                key = self.identify(name, path.parent)
                try:
                    if path.name == 'run.json':
                        out['runs'].append(runs.load(self.reader, path.parent, key, name, now))
                    elif path.name == 'selection.json':
                        out['pruning'].append(pruning.load(self.reader, path.parent, key, name))
                    elif path.name == 'analysis.json':
                        out['analyses'].append(analyses.load(self.reader, path.parent, key, name))
                    elif path.name == 'plan.json':
                        plans.append((path, name, key))
                    elif is_hardware(path):
                        reports.append((path, name, f'{key}~{path.stem}'))
                except (ValueError, KeyError, TypeError, AttributeError, OSError) as e:
                    out['problems'].append(dict(file=str(path), message=f'{type(e).__name__}: {e}'))
        for path, name, key in plans:
            try:
                p = extras.plan(self.reader, path, name, key, out['runs'])
                if p:
                    out['plans'].append(p)
            except (ValueError, AttributeError, OSError) as e:
                out['problems'].append(dict(file=str(path), message=f'{type(e).__name__}: {e}'))
        self.link_pruning(out)
        self.link_hardware(out, reports)
        out['archive'] = extras.archive(self.repo)
        out['baselines'] = extras.baselines(self.repo)
        out['budget'] = extras.budget(self.repo)
        out['planner'], out['planner_note'] = planner.load(self.repo, out)
        out['seeds'] = seeds.load(out)
        out['milestones'] = extras.milestones(out)
        return out

    @staticmethod
    def link_pruning(out):
        """Connect experiments to their training runs by checkpoint hash."""
        for p in out['pruning']:
            if p['withheld']:
                continue
            same = [r for r in out['runs'] if r.get('checkpoint_sha256') in p['checkpoints']]
            # Copies of one checkpoint can exist in several folders. Prefer the one next to the experiment.
            same.sort(key=lambda r: r['source'] != p['source'])
            linked = {r['checkpoint_sha256']: r for r in reversed(same)}
            p['runs'] = [linked[c]['id'] for c in p['checkpoints'] if c in linked]
            if not p['labels']:
                p['labels'] = [f'{r["model"]}-n{r["members"]}-s{r["seed"]}' for r in linked.values()]
                for m in p['pool']:
                    for r in linked.values():
                        m.update(architecture=r['architectures'][0], model=r['model'], seed=r['seed'])

    def link_hardware(self, out, reports):
        def add(h, **more):
            out['hardware'].append(dict(h, **more))

        for path, name, key in reports:
            h = extras.hardware_report(self.reader, path, key, name)
            if not h:
                continue
            # Inside a run directory, or named after the first 12 characters of a checkpoint hash.
            run = next((r for r in out['runs'] if r['path'] == str(path.parent) or
                        (r.get('checkpoint_sha256') or '-')[:12] == path.stem[:12]), None)
            # The run's accuracy belongs only to the complete circuit of all its members.
            part, kept = h.get('scope') != 'circuit', h.pop('kept')
            whole = run and not part and (kept is None or len(kept) == run['members'])
            best = run.get('best') or {} if whole else {}
            add(h, origin='experiment', run=run and run['id'], experiment=None,
                members=len(kept) if kept else run and run['members'],
                architecture=run['architectures'][0] if run and len(run['architectures']) == 1 else None,
                label=(f'{run["model"]} n{run["members"]} s{run["seed"]}' if run else path.stem)
                + (f', members {"+".join(map(str, kept))} kept' if run and kept and len(kept) != run['members'] else '')
                + (' (one part, not a circuit)' if part else ''),
                smoke=bool(run and run['smoke']), accuracy=best.get('accuracy'),
                accuracy_role='validation' if best.get('accuracy') is not None else None)
        for p in out['pruning']:
            for i, r in enumerate(p['results']):
                if r['luts'] is None:
                    continue
                m = r['explore'] or {}
                kinds = {x['architecture'] for x in p['pool']}
                add({k: None for k in extras.HARDWARE_KEYS}, id=f'{p["id"]}~{i}', source=p['source'], file=p['path'],
                    luts=r['luts'], stage='estimated', scope='circuit', method='lutens estimate', part=None,
                    clock_period_ns=None, components={}, verified=False, notes=[], origin='experiment', run=None,
                    experiment=p['id'], members=r['keep'], architecture=kinds.pop() if len(kinds) == 1 else None,
                    label=f'{"+".join(p["labels"])} · {r["selector"]} {r["keep"]}', smoke=p['smoke'],
                    accuracy=m.get('accuracy'), accuracy_role='explore' if m else None)
        for path in sorted((self.repo / 'dashboard/reference').glob('hardware*.json')):
            h = extras.hardware_report(self.reader, path, f'reference~{path.stem}', 'reference')
            if h:
                h.pop('kept')
                add(h, origin='reference', run=None, experiment=None, members=1, architecture=None,
                    label=path.stem.replace('hardware-', '').replace('-', ' '), smoke=False, accuracy=None,
                    accuracy_role=None)

    def curves(self, ids):
        out = {}
        for i in ids:
            folder = self.folder(i)
            if folder:
                out[i] = runs.epochs(self.reader, folder)[0]
        return out
