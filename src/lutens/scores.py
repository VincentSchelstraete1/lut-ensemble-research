"""Member score files: what every member said about every row of one role.

Selection and combining work only from these, so they need neither the model nor the dataset.
A file states exactly what it holds. Files that do not belong together are refused.
"""
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .data import CLASSES, SHA256, load, roles, row_hash
from .device import ROOT
from .models.ensemble import member_ids
from .train import codes_of

FORMAT = 'lutens-scores-1'
# These must be equal before two files may be put in one pool.
MUST_MATCH = ('format', 'protocol', 'smoke', 'role', 'rows', 'dataset_sha256', 'classes', 'training_rows',
              'representation')


@dataclass(frozen=True)
class MemberScores:
    scores: torch.Tensor   # float32 [rows, members, classes]
    codes: torch.Tensor    # int32, same shape: scores = codes * scale + offset
    labels: torch.Tensor   # int64 [rows]
    rows: np.ndarray       # dataset row numbers, in order
    members: list          # one dict per member: id, checkpoint_sha256, index, architecture, model, seed, scale, offset, bits
    meta: dict             # MUST_MATCH fields plus how the scores were made

    @property
    def ids(self):
        return [m['id'] for m in self.members]

    def positions(self, ids):
        if set(ids) - set(self.ids):
            raise ValueError(f'Members {sorted(set(ids) - set(self.ids))} are not in this pool')
        return member_ids([self.ids.index(i) for i in ids], len(self.members))

    def subset(self, positions):
        p = member_ids(positions, len(self.members))
        return MemberScores(self.scores[:, p], self.codes[:, p], self.labels, self.rows,
                            [self.members[i] for i in p], self.meta)

    def digest(self):
        h = hashlib.sha256(json.dumps([self.members, self.meta], sort_keys=True).encode())
        for a in (self.scores.numpy(), self.labels.numpy(), self.rows.astype('<i8')):
            h.update(a.tobytes())
        return h.hexdigest()

    def check(self):
        n, m, c = self.scores.shape
        if (self.scores.dtype != torch.float32 or self.codes.shape != self.scores.shape or m != len(self.members)
                or self.labels.shape != (n,) or len(self.rows) != n or c != len(self.meta['classes'])):
            raise ValueError('Score file has inconsistent shapes')
        if self.meta['format'] != FORMAT or row_hash(self.rows) != self.meta['rows']:
            raise ValueError('Score file format or row numbers do not match its metadata')
        if len(set(self.ids)) != m:
            raise ValueError('The same member appears twice')
        if not torch.isfinite(self.scores).all() or self.labels.min() < 0 or self.labels.max() >= c:
            raise ValueError('Invalid scores or labels')
        for i, info in enumerate(self.members):
            half = 2 ** (info['bits'] - 1)
            if self.codes[:, i].min() < -half or self.codes[:, i].max() >= half:
                raise ValueError(f'{info["id"]}: codes exceed {info["bits"]} signed bits')
        fmt = [(info['scale'], info['offset'], info['bits']) for info in self.members]
        if not torch.equal(codes_of(self.scores, fmt), self.codes):
            raise ValueError('Codes do not match scores')
        return self

    def save(self, path):
        self.check()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as f:
            np.savez_compressed(f, scores=self.scores.numpy(), codes=self.codes.numpy(), labels=self.labels.numpy(),
                                rows=self.rows, members=json.dumps(self.members), meta=json.dumps(self.meta),
                                digest=self.digest())

    @staticmethod
    def load(path):
        with np.load(path, allow_pickle=False) as f:
            s = MemberScores(torch.from_numpy(f['scores']), torch.from_numpy(f['codes']),
                             torch.from_numpy(f['labels']), f['rows'], json.loads(str(f['members'])),
                             json.loads(str(f['meta'])))
            if str(f['digest']) != s.digest():
                raise ValueError(f'{path} is corrupt')
        return s.check()


def pool(parts):
    """Put members of several checkpoints side by side, after checking that they are comparable.

    Scales are kept per member, not equalized. A combiner that needs a common scale must say so.
    """
    first = parts[0]
    for p in parts[1:]:
        wrong = [k for k in MUST_MATCH if p.meta[k] != first.meta[k]]
        if wrong or not np.array_equal(p.rows, first.rows) or not torch.equal(p.labels, first.labels):
            raise ValueError(f'Cannot pool {first.ids[0]} with {p.ids[0]}: different {wrong or "rows or labels"}')
    return MemberScores(torch.cat([p.scores for p in parts], 1), torch.cat([p.codes for p in parts], 1),
                        first.labels, first.rows, [m for p in parts for m in p.members], first.meta).check()


@torch.no_grad()
def compute(run, split, device='cpu', batch=1024):
    """Scores of every member, with two self-checks on the way.

    1. Summed member scores equal the ensemble's own output.
    2. A physically smaller ensemble gives exactly the cached scores of the members it holds.
    """
    model = run.model(device)
    n = model.n_members
    half = list(range(0, n, 2))
    small = model.keep(half).eval()
    parts = []
    for x in split.x.split(batch):
        x = x.to(device)
        s = model.member_scores(x)
        if not torch.equal(model(x), s.sum(1)):
            raise ValueError('Member scores do not add up to the ensemble output')
        if not torch.equal(small.member_scores(x), s[:, half]):
            raise ValueError('A physically pruned model disagrees with the cached members')
        parts.append(s.cpu())
    scores, fmt = torch.cat(parts).float(), model.score_format()
    members = [dict(id=f'{run.checkpoint_sha256[:12]}:{i}', checkpoint_sha256=run.checkpoint_sha256, index=i,
                    architecture=spec['architecture'], model=run.config['name'], seed=run.config['seed'],
                    layout=run.config['layout'], scale=s, offset=o, bits=b)
               for i, (spec, (s, o, b)) in enumerate(zip(run.config['specs'], fmt))]
    return scores, codes_of(scores, fmt), members


def extract(run, protocol, role, smoke=False, device='cpu', data_path=None, cache=None):
    """Load this run's scores for one role from the cache, or compute and cache them.

    The cache is separate from run directories, so those, including older study runs, stay unchanged.
    """
    if role in ('train', 'checkpoint'):
        raise ValueError('Scores on rows used for training or epoch choice would be optimistic')
    run.check_protocol(protocol, smoke)
    rows = roles(protocol, smoke)[role]
    meta = dict(format=FORMAT, protocol=protocol, smoke=smoke, role=role, rows=row_hash(rows),
                dataset_sha256=SHA256, classes=list(CLASSES), training_rows=run.rows,
                representation='member score after its last quantizer, before combining')
    cache = Path(cache or ROOT / 'runs/scores')
    path = cache / f'{run.checkpoint_sha256[:16]}-{protocol}{"-smoke" if smoke else ""}-{role}.npz'
    if path.exists():
        s = MemberScores.load(path)
        if {k: s.meta[k] for k in meta} != meta or {m['checkpoint_sha256'] for m in s.members} != {run.checkpoint_sha256}:
            raise ValueError(f'{path} does not belong to {run.path} on {protocol}/{role}')
        return s
    split = load(protocol, [role], smoke, data_path)[role]
    scores, codes, members = compute(run, split, device)
    s = MemberScores(scores, codes, split.y, np.array(split.rows), members,
                     dict(meta, computed_on=str(torch.device(device).type)))
    s.save(path)
    return s
