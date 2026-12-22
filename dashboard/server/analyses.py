"""Results of `lutens analyze`: how the members of a pool differ. Selection rows only."""
from pathlib import Path

from .pruning import PROTECTED

KEYS = ('protocol', 'classes', 'members', 'pairs', 'ensemble', 'estimated_circuit_luts')


def load(reader, folder, key, source):
    folder = Path(folder)
    a = reader.json(folder / 'analysis.json')
    if a.get('kind') != 'lutens-analysis':
        raise ValueError('not written by lutens analyze')
    if a.get('role') != 'select':
        why = 'protected rows' if a.get('role') in PROTECTED else 'rows that are not for choosing members'
        raise ValueError(f'made on {why}, so it is not shown')
    luts = a.get('member_luts') or [None] * len(a['pool'])
    return dict({k: a.get(k) for k in KEYS}, id=key, source=source, folder=folder.name, path=str(folder), smoke=bool(a.get('smoke')),
                rows=a['rows']['n'], labels=[r['label'] for r in a['runs']], checkpoints=[r['sha256'] for r in a['runs']],
                pool=[dict(architecture=m['architecture'], model=m['model'], index=m['index'], seed=m['seed'], luts=l)
                      for m, l in zip(a['pool'], luts)],
                updated_at=(folder / 'analysis.json').stat().st_mtime,
                provenance={k: a.get(k) for k in ('commit', 'dirty', 'device', 'threads') if k in a})
