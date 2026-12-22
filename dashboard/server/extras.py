"""Hardware reports, planned matrices, the authors' archived scores, the budget decision and milestones."""
import re
from pathlib import Path

HARDWARE_KEYS = ('luts', 'flip_flops', 'dsps', 'brams', 'latency_cycles', 'latency_ns', 'fmax_mhz',
                 'throughput_per_s')
HARDWARE_DETAILS = dict(components={}, component_flip_flops={}, member_costs=[], excludes=[], notes=[], verified=False, method=None)
STAGES = ('estimated', 'synthesized', 'placed_and_routed')


def hardware_report(reader, path, report_id, source):
    """A file written by lutens.hardware.HardwareReport.save, or by `lutens cost`. None = unknown."""
    r = reader.json(path)
    if not isinstance(r, dict) or r.get('stage') not in STAGES:
        return None
    members = r.get('members') or []
    return dict({k: r.get(k) for k in HARDWARE_KEYS}, id=report_id, source=source, file=str(path), stage=r['stage'],
                scope=r.get('scope'), method=r.get('source'), part=r.get('part'),
                clock_period_ns=r.get('clock_period_ns'), components=r.get('components') or {},
                component_flip_flops=r.get('component_flip_flops') or {},
                member_costs=[{k: m.get(k) for k in ('position', 'architecture', 'luts', 'flip_flops')} for m in members],
                excludes=r.get('excludes') or [], verified=bool(r.get('functionally_verified')), notes=r.get('notes') or [],
                circuit=r.get('circuit') or None)


def exported_circuit(reader, path, report_id, source):
    """The estimate of a design written by `lutens export`, whose circuit.json says what it is."""
    c = reader.json(path)
    if not isinstance(c, dict) or c.get('kind') != 'lutens-circuit':
        return None
    h = hardware_report(reader, path.parent / 'cost.json', report_id, source)
    if h:
        h['circuit'] = dict(checkpoint_sha256=c['run']['sha256'], label=c['run']['label'], smoke=c['smoke'],
                            archived=bool(c['run'].get('archived')), trained_members=c['trained_members'],
                            kept_members=c['kept_members'], architectures=[m['architecture'] for m in c['members']])
    return h


def plan(reader, path, source, root_id, runs):
    """Planned runs of a study.py root and how far each one is."""
    planned = reader.json(path)
    if not isinstance(planned, list):
        return None
    done = {(r.get('members'), r.get('seed')): r for r in runs if r['id'].startswith(root_id + '~') and not r['smoke']}
    items = []
    for c in planned:
        r = done.get((c.get('ensemble_size'), c.get('seed')))
        items.append(dict(model=c.get('family'), members=c.get('ensemble_size'), seed=c.get('seed'),
                          epochs=c.get('epochs'), smoke=bool(c.get('smoke')), run=r and r['id'],
                          status=r['status'] if r else 'planned'))
    # A study folder used only for smoke runs still holds a full plan. It was never begun.
    return dict(id=root_id, source=source, name=Path(path).parent.name, items=items,
                started=any(i['run'] for i in items),
                updated_at=max((r['updated_at'] for r in done.values() if 'updated_at' in r), default=None))


ARCHIVES = (   # folder pattern below reference/, model, architecture
    ('logicnets/archived/averaging', r'small_shared_input_output_layers_ensemble_size(\d+)', 'LogicNet-S', 'logicnets'),
    ('polylut/archived/averaging', r'averaging_jsc_xxs_deg3_shared_io_ensemble_size(\d+)', 'PolyLUT-XXS', 'polylut'),
    ('polylut/archived/averaging', r'averaging_jsc_xs_deg3_shared_io_ensemble_size(\d+)', 'PolyLUT-XS', 'polylut'),
)


def archive(repo):
    """Test accuracies stored by the original authors. Their test split and selection, not ours."""
    out = []
    for folder, pattern, model, architecture in ARCHIVES:
        for path in sorted((repo / 'reference' / folder).glob('*/*accuracy.txt')):
            m = re.match(pattern + r'(_seed\d+)?$', path.parent.name)
            if m:
                try:
                    value = float(path.read_text().split()[0])
                except (ValueError, IndexError):
                    continue
                out.append(dict(model=model, architecture=architecture, members=int(m.group(1)), accuracy=value,
                                file=str(path.relative_to(repo))))
    return sorted(out, key=lambda r: (r['model'], r['members']))


def baselines(repo):
    """Models with a configuration file. Two lines are read, so no YAML package is needed."""
    out = []
    for path in sorted((repo / 'configs').glob('*/*.yml')):
        found = dict(re.findall(r'^(name|architecture):\s*(\S+)', path.read_text(), re.M))
        if len(found) == 2:
            out.append(dict(found, file=str(path.relative_to(repo))))
    return out


def budget(repo):
    path = repo / 'docs/baseline/BUDGET.md'
    if not path.exists():
        return None
    text = path.read_text()
    found = re.search(r'\*\*Decision: (\d+) epochs', text)
    rule = re.search(r'## Rule[^\n]*\n+(.*?)\n\n', text, re.S)
    return dict(epochs=int(found.group(1)), rule=' '.join(rule.group(1).split()) if rule else None,
                file=str(path.relative_to(repo))) if found else None


def milestones(index):
    """Progress is computed from the files. To add a milestone, add a line here."""
    full = [r for r in index['runs'] if not r['smoke'] and r['status'] == 'complete']
    explored = [p for p in index['pruning'] if not p['smoke'] and p.get('explored')]
    tools = [h for h in index['hardware'] if h['stage'] != 'estimated' and h['origin'] == 'experiment']
    matrix = [i for p in index['plans'] if p['started'] and len(p['items']) > 1 for i in p['items']]
    done = sum(i['status'] == 'complete' for i in matrix)

    def trained(architecture):
        return any(architecture in r['architectures'] for r in full)

    def item(title, value, total, detail):
        return dict(title=title, value=value, total=total, detail=detail)

    b = index['budget']
    return [
        item('Training budget decided', int(bool(b)), 1, f'{b["epochs"]} epochs' if b else 'No decision recorded'),
        item('NeuraLUT baseline matrix', done, len(matrix) or 1, 'Sizes and seeds from the study plan'),
        item('LogicNets full-length run', int(trained('logicnets')), 1, 'Smoke runs do not count'),
        item('PolyLUT full-length run', int(trained('polylut')), 1, 'Smoke runs do not count'),
        item('Pruning measured on a full-length ensemble', int(bool(explored)), 1, 'Frozen choices, explore rows'),
        item('Synthesized ensemble', int(bool(tools)), 1, 'A Vivado result for one of our own models'),
    ]
