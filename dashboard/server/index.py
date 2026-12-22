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
                    elif path.name == 'circuit.json' or is_hardware(path):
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
        """Connect records to runs and pruning results, so each circuit gets the accuracy of exactly that circuit."""
        subsets = {}   # (checkpoint, kept members) -> (experiment, result) measured on explore rows
        for p in out['pruning']:
            if len(p.get('checkpoints') or []) == 1:   # members of several runs have no circuit
                for r in p['results']:
                    key = p['checkpoints'][0], tuple(sorted(p['pool'][i]['index'] for i in r['members']))
                    if key not in subsets or r['explore'] and not subsets[key][1]['explore']:
                        subsets[key] = p, r
        estimates, records = {}, []
        for path, name, key in reports:
            try:
                load = extras.exported_circuit if path.name == 'circuit.json' else extras.hardware_report
                h = load(self.reader, path, key, name)
                if h:
                    h = self.identify_circuit(out, h, path)
            except (ValueError, KeyError, TypeError, AttributeError, OSError) as e:
                out['problems'].append(dict(file=str(path), message=f'{type(e).__name__}: {e}'))
                continue
            if not h:
                continue
            twin = estimates.get(h['circuit_key']) if h['stage'] == 'estimated' and h['scope'] == 'circuit' else None
            if twin and twin['luts'] == h['luts']:   # one estimate per circuit, the one that knows more
                if h['flip_flops'] is not None and twin['flip_flops'] is None:
                    records[records.index(twin)] = estimates[h['circuit_key']] = h
                continue
            if h['stage'] == 'estimated' and h['scope'] == 'circuit' and h['circuit_key']:
                estimates[h['circuit_key']] = h
            records.append(h)

        for p in out['pruning']:
            chosen = {}   # each circuit once, however many methods chose it
            for i, r in enumerate(p['results']):
                chosen.setdefault(tuple(sorted(r['members'])), []).append((i, r))
            for kept, results in chosen.items():
                i, r = results[0]
                pool = [p['pool'][m] for m in kept]
                key = self.circuit_key(p['checkpoints'][0], [m['index'] for m in pool]) if len(p['checkpoints']) == 1 else None
                known = estimates.get(key)
                if known and r['luts'] in (None, known['luts']):   # an exported design also knows registers and parts
                    known['shown'] = True
                    details = {k: known[k] for k in (*extras.HARDWARE_KEYS, *extras.HARDWARE_DETAILS)}
                elif r['luts'] is not None:
                    details = dict.fromkeys(extras.HARDWARE_KEYS) | extras.HARDWARE_DETAILS | dict(
                        luts=r['luts'], method='lutens estimate')
                else:
                    continue
                m, kinds = r['explore'] or {}, sorted({x['architecture'] for x in pool if x['architecture']})
                out['hardware'].append(dict(
                    details, id=f'{p["id"]}~{i}', source=p['source'], file=p['path'], stage='estimated', scope='circuit',
                    part=None, clock_period_ns=None, origin='experiment', run=None, experiment=p['id'], members=len(kept),
                    architecture=kinds[0] if len(kinds) == 1 else None, architectures=kinds, circuit_key=key,
                    chosen_by=sorted({x['selector'] for _, x in results}),
                    label=f'{"+".join(p["labels"])}, ' + ('all members' if len(kept) == len(p['pool'])
                                                         else f'members {"+".join(map(str, kept))} kept'),
                    smoke=p['smoke'], accuracy=m.get('accuracy'), accuracy_role='explore' if m else None))

        for h in records:
            c = h.pop('circuit') or {}
            shown, pruned = h.pop('shown', False), h.pop('pruned')
            if pruned and shown:
                continue   # already listed with its selector and accuracy
            found = subsets.get((c.get('checkpoint_sha256'), tuple(sorted(c.get('kept_members') or [])))) if pruned else None
            if found and found[1]['explore']:
                h.update(experiment=found[0]['id'], accuracy=found[1]['explore'].get('accuracy'), accuracy_role='explore')
            out['hardware'].append(h)
        for path in sorted((self.repo / 'dashboard/reference').glob('hardware*.json')):
            h = extras.hardware_report(self.reader, path, f'reference~{path.stem}', 'reference')
            if h:
                h = self.identify_circuit(out, h, path)
                h.pop('circuit'), h.pop('pruned')
                out['hardware'].append(dict(h, origin='reference', label='LogicNet-S, circuit archived by its authors'))

    @staticmethod
    def circuit_key(checkpoint, kept):
        """The same key means the same trained weights and kept members, whatever tool measured them."""
        return f'{checkpoint[:12]}|{",".join(map(str, sorted(kept)))}' if checkpoint and kept else None

    def identify_circuit(self, out, h, path):
        """Say which run and members a record is about. The run's accuracy belongs only to its complete circuit."""
        c, runs = h['circuit'] or {}, out['runs']
        if c:
            same = [r for r in runs if r.get('checkpoint_sha256') == c['checkpoint_sha256']]
            run = next((r for r in same if r['source'] == h['source']), same[0] if same else None)
        else:   # inside a run directory, or named after the first 12 characters of a checkpoint hash
            run = next((r for r in runs if r['path'] == str(path.parent) or
                        (r.get('checkpoint_sha256') or '-')[:12] == path.stem[:12]), None)
        part = h['scope'] != 'circuit'
        trained = c.get('trained_members') or (run and run['members'])
        kept = c.get('kept_members') or [m['position'] for m in h['member_costs']] or None
        pruned = bool(kept and trained and len(kept) != trained)
        kinds = set(c.get('architectures') or [m['architecture'] for m in h['member_costs'] if m['architecture']]
                    or (run or {}).get('architectures') or [])
        best = (run.get('best') or {}) if run and not part and not pruned else {}
        checkpoint = c.get('checkpoint_sha256') or (run or {}).get('checkpoint_sha256')
        everyone = kept or (list(range(trained)) if trained else None)
        label = f'{run["model"]} n{run["members"]} s{run["seed"]}' if run else c.get('label') or path.stem
        if c.get('archived'):
            label += ', our circuit'
        if pruned:
            label += f', members {"+".join(map(str, kept))} kept'
        if part:
            label += ' (one part, not a circuit)'
        if h['stage'] != 'estimated' and h['clock_period_ns']:
            label += f' · {h["clock_period_ns"]:g} ns target'
        return dict(h, origin='reference' if c.get('archived') else 'experiment', run=run and run['id'], experiment=None, chosen_by=[],
                    members=len(everyone) if everyone else None, pruned=pruned,
                    architecture=next(iter(kinds)) if len(kinds) == 1 else None, architectures=sorted(kinds),
                    circuit_key=None if part else self.circuit_key(checkpoint, everyone), label=label,
                    smoke=bool(c.get('smoke') or run and run['smoke']), accuracy=best.get('accuracy'),
                    accuracy_role='validation' if best.get('accuracy') is not None else None)

    def curves(self, ids):
        out = {}
        for i in ids:
            folder = self.folder(i)
            if folder:
                out[i] = runs.epochs(self.reader, folder)[0]
        return out
