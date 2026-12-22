"""Training runs of `lutens train` and `study.py`, brought into one shape.

Only named fields are copied, so an unexpected entry in a record never reaches the browser.
"""
import hashlib
import json
from pathlib import Path

FAMILY = {'NeuraLUT': 'neuralut', 'LogicNet': 'logicnets', 'PolyLUT': 'polylut'}
SPEC_KEYS = ('architecture', 'degree', 'layer_width', 'hidden_layers', 'input_bitwidth', 'hidden_bitwidth',
             'output_bitwidth', 'input_fanin', 'hidden_fanin', 'output_fanin', 'shared_input_bitwidth',
             'shared_output_bitwidth')
TRAINING_KEYS = ('epochs', 'batch_size', 'learning_rate', 'weight_decay', 'betas', 'period_epochs', 'aggregation',
                 'optimizer', 'schedule', 'loss', 'shuffle_seed', 'snapshot_every')
PROVENANCE_KEYS = ('commit', 'dirty', 'device', 'threads', 'platform', 'machine', 'python', 'versions', 'scaler',
                   'selection', 'gpu', 'cuda')
# Where a fine-tuning run began: a trained checkpoint and the members a frozen choice kept.
START_KEYS = ('checkpoint_sha256', 'trained_members', 'trained_epochs', 'kept_members', 'selector', 'label')
# Runs with equal values here saw the same data under the same budget and may be compared.
BUDGET_KEYS = ('epochs', 'batch_size', 'learning_rate', 'period_epochs', 'aggregation')


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()[:10]


def pick(d, keys):
    return {k: d[k] for k in keys if k in (d or {})}


def epochs(reader, folder):
    """Per-epoch rows with fixed names. Training accuracy is absent because no trainer records it."""
    rows, bad = reader.lines(Path(folder) / 'epochs.jsonl')
    out = []
    for r in rows:
        v = r.get('checkpoint') or r.get('validation') or {}
        if 'epoch' in r:
            out.append(dict(epoch=r['epoch'], train_loss=r.get('train_loss'), val_loss=v.get('loss'),
                            val_accuracy=v.get('tie_split_accuracy_pct'), val_accuracy_argmax=v.get('accuracy'),
                            ties=v.get('code_ties'), rows=v.get('n'), seconds=r.get('seconds'),
                            lr=r.get('lr', r.get('lr_start'))))
    return out, bad


def best(rows):
    """First epoch with the highest validation accuracy: the rule both trainers use."""
    rows = [r for r in rows if r['val_accuracy'] is not None]
    return max(rows, key=lambda r: r['val_accuracy']) if rows else None


def cycles(rows, period):
    """Best checkpoint so far at the end of each learning-rate cycle, as in convergence.py."""
    out = []
    for stop in range(period, len(rows) + 1, period) if period else ():
        b = best(rows[:stop])
        if b:
            out.append(dict(stop=stop, best_epoch=b['epoch'], best_accuracy=b['val_accuracy'],
                            loss_at_best=b['val_loss'], val_loss_end=rows[stop - 1]['val_loss'],
                            train_loss_end=rows[stop - 1]['train_loss']))
    return out


def configuration(record):
    """study.py and lutens configurations in one form."""
    c = record.get('config') or {}
    if record.get('kind') == 'lutens-run':
        specs = c.get('specs') or []
        return dict(name=c.get('name'), layout=c.get('layout'), specs=specs, training=c.get('training') or {},
                    seed=c.get('seed'), protocol=c.get('protocol'), smoke=bool(c.get('smoke')))
    name = c.get('family') or 'Unknown'
    spec = dict(c, architecture=FAMILY.get(name.split('-')[0], name.split('-')[0].lower()))
    hybrid = c.get('shared_input_layer') and c.get('shared_output_layer')
    return dict(name=name, layout='hybrid' if hybrid else 'single', specs=[spec] * (c.get('ensemble_size') or 0),
                training=c, seed=c.get('seed'), protocol=c.get('protocol'), smoke=bool(c.get('smoke')))


def status_of(recorded, age, per_epoch):
    """A run that says 'running' but has been silent for long was probably stopped."""
    if recorded != 'running':
        return recorded or 'unknown'
    return 'running' if age < max(180, 8 * (per_epoch or 0)) else 'stalled'


def load(reader, folder, run_id, source, now):
    folder = Path(folder)
    base = dict(id=run_id, source=source, folder=folder.name, path=str(folder), problems=[])
    try:
        record = reader.json(folder / 'run.json')
        if not isinstance(record, dict):
            raise ValueError('run.json is not an object')
        rows, bad = epochs(reader, folder)
    except (ValueError, OSError) as e:
        return dict(base, status='unreadable', smoke=False, problems=[str(e)])
    if bad:
        base['problems'].append(f'{bad} unreadable line(s) in epochs.jsonl were skipped')
    c = configuration(record)
    specs = [pick(s, SPEC_KEYS) for s in c['specs']]
    training = pick(c['training'], TRAINING_KEYS)
    data = record.get('active_rows') or record.get('rows') or {}
    roles = {k: pick(data[k], ('n', 'sha256')) for k in ('train', 'checkpoint') if k in data}
    d = record.get('data') or record.get('dataset') or {}
    dataset = d.get('dataset') or ('CERNBox JSC' if d.get('sha256') else None)
    dataset_hash = d.get('sha256') or d.get('md5')

    stamps = [p.stat().st_mtime for p in (folder / 'run.json', folder / 'epochs.jsonl') if p.exists()]
    updated = max(stamps, default=now)
    elapsed = rows[-1]['seconds'] if rows else None
    per_epoch = elapsed / len(rows) if elapsed else None
    cost = record.get('cost') or {}
    planned = training.get('epochs')
    status = status_of(record.get('status'), now - updated, per_epoch)
    b = best(rows)
    final = status == 'complete' and isinstance(record.get('checkpoint'), dict)
    v = record['checkpoint'] if final else {}
    result = None
    if final or b:
        result = dict(epoch=record.get('best_epoch') if final else b['epoch'],
                      accuracy=v.get('tie_split_accuracy_pct') if final else b['val_accuracy'],
                      accuracy_argmax=v.get('accuracy') if final else b['val_accuracy_argmax'],
                      loss=v.get('loss') if final else b['val_loss'], rows=v.get('n') if final else b['rows'],
                      final=final)
    checkpoints = [dict(name=p.name, bytes=p.stat().st_size) for p in sorted(folder.glob('best*.pt'))]
    budget = pick(training, BUDGET_KEYS)
    comparable = dict(budget, smoke=c['smoke'], dataset=dataset_hash,
                      rows={k: r.get('sha256') for k, r in roles.items()})
    command = record.get('command')
    return dict(
        base, status=status, smoke=c['smoke'], legacy=record.get('kind') != 'lutens-run',
        model=c['name'], layout=c['layout'], members=len(specs), seed=c['seed'],
        architectures=sorted({s.get('architecture', 'unknown') for s in specs}), spec=specs[0] if specs else {},
        variant=fingerprint([specs[:1], c['layout']]), training=training, protocol=c['protocol'],
        dataset=dataset, dataset_hash=dataset_hash, rows=roles,
        cohort=fingerprint(comparable), epochs_done=len(rows), epochs_planned=planned, best=result,
        latest=rows[-1] if rows else None, cycles=cycles(rows, training.get('period_epochs')),
        seconds=cost.get('wall_seconds', cost.get('train_seconds', elapsed)), cpu_seconds=cost.get('cpu_seconds'),
        seconds_per_epoch=per_epoch, parameters=cost.get('trainable_parameters'),
        eta_seconds=per_epoch * (planned - len(rows)) if status == 'running' and per_epoch and planned else None,
        updated_at=updated, checkpoints=checkpoints, checkpoint_sha256=record.get('sha256'),
        start=pick(record['config'].get('start'), START_KEYS) if (record.get('config') or {}).get('start') else None,
        resumed=len(record.get('resumed') or []), error=record.get('error') if status == 'failed' else None,
        provenance=dict(pick(record, PROVENANCE_KEYS),
                        command=' '.join(command) if isinstance(command, list) else command))
