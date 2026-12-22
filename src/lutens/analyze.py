"""How the members of a pool differ and complement each other, on the `select` rows only.

The role is fixed. These numbers are meant to be looked at while choosing members, and `select` exists
for that. `explore` stays untouched until a choice is frozen, and held-out rows cannot be read at all.

Few-bit scores tie often. A member that ties two classes gives each half a vote, as in the accuracy.
"""
import time
from pathlib import Path

import torch

from .combine import combiner as get_combiner
from .combine import one_scale
from .device import provenance
from .experiment import PROTOCOL, estimators, load_pool
from .metrics import measure
from .runs import open_run
from .train import dump

ROLE = 'select'


def votes(scores):
    """One vote per row, shared by the classes tied at the top. [rows, (members,) classes], float64."""
    top = (scores == scores.amax(-1, keepdim=True)).double()
    return top / top.sum(-1, keepdim=True)


def confusion(v, labels):
    """Percent of each true class (row) that is given to each class (column)."""
    n = v.size(-1)
    table = torch.zeros(n, n, dtype=torch.double).index_add_(0, labels, v)
    return 100 * table / torch.bincount(labels, minlength=n).unsqueeze(1)


def pairs(v, credit):
    """Member by member. All in percent, except the correlation.

    agreement          overlap of the two votes: 100 for equal predictions, 0 for different classes
    error_correlation  Pearson correlation of being right. Low means that errors fall on other rows.
                       None if a member is always equally right.
    rescue[i][j]       credit j earns where i does not: how much j could add to i
    """
    m = v.size(1)
    centred = credit - credit.mean(0)
    sd = centred.square().mean(0).sqrt()
    agreement, correlation, rescue = ([[None] * m for _ in range(m)] for _ in range(3))
    for i in range(m):
        for j in range(m):
            agreement[i][j] = 100 * torch.minimum(v[:, i], v[:, j]).sum(1).mean().item()
            if sd[i] > 0 and sd[j] > 0:
                correlation[i][j] = 1. if i == j else ((centred[:, i] * centred[:, j]).mean() / (sd[i] * sd[j])).item()
            rescue[i][j] = 100 * (credit[:, j] - credit[:, i]).clamp(min=0).mean().item()
    return dict(agreement=agreement, error_correlation=correlation, rescue=rescue)


def off_diagonal_mean(table):
    values = [x for i, row in enumerate(table) for j, x in enumerate(row) if i != j]
    return sum(values) / len(values) if values and None not in values else None


def analyze(s):
    """Everything about one MemberScores pool, as plain numbers."""
    if s.meta['role'] != ROLE:
        raise ValueError(f'Members are analyzed on the {ROLE} role, not on {s.meta["role"]}')
    n, rows = len(s.members), torch.arange(len(s.labels))
    combine, exact = get_combiner('sum'), one_scale(s.members)

    def whole(positions):
        part = s.subset(positions)
        return measure(combine.combine(part.scores, None, part.members), s.labels, part.codes.sum(1) if exact else None)

    v = votes(s.scores)
    credit = v[rows, :, s.labels]   # [rows, members]: the share of a right answer
    # Codes make ties exact. Members on different scales have only their scores.
    total = votes(s.codes.sum(1) if exact else combine.combine(s.scores, None, s.members))
    together = total[rows, s.labels]
    full, best = whole(range(n)), credit.amax(1)
    members = []
    for i in range(n):
        alone, rest = whole([i]), whole([j for j in range(n) if j != i]) if n > 1 else None
        table = confusion(v[:, i], s.labels)
        members.append(dict(accuracy=100 * credit[:, i].mean().item(), loss=alone['loss'],
                            tied_rows=100 * alone['ties'] / len(rows), recall=table.diagonal().tolist(),
                            confusion=table.tolist(),
                            accuracy_without=rest and rest['tie_split_accuracy_pct'], loss_without=rest and rest['loss']))
    p = pairs(v, credit)
    return dict(
        members=members, pairs=p,
        ensemble=dict(
            accuracy=full['tie_split_accuracy_pct'], loss=full['loss'], recall=confusion(total, s.labels).diagonal().tolist(),
            confusion=confusion(total, s.labels).tolist(),
            mean_member=sum(m['accuracy'] for m in members) / n, best_member=max(m['accuracy'] for m in members),
            # The limit for rules that pass on one member's answer per row. A sum can go beyond it: it can be
            # right where every single member is wrong.
            any_member=100 * best.mean().item(),
            missed=100 * (best - together).clamp(min=0).mean().item(),
            mean_agreement=off_diagonal_mean(p['agreement']), mean_error_correlation=off_diagonal_mean(p['error_correlation'])))


def run(out, run_paths, smoke=False, **where):
    out = Path(out)
    if out.exists():
        raise FileExistsError(f'{out} exists')
    start = time.monotonic()
    runs = [open_run(p) for p in run_paths]
    s = load_pool(runs, ROLE, smoke, **where)
    result = analyze(s)
    costs, circuit = estimators(runs, 'sum')
    out.mkdir(parents=True)
    dump(out / 'analysis.json', dict(
        kind='lutens-analysis', protocol=PROTOCOL, smoke=smoke, role=ROLE, combiner='sum', rows=s.meta['rows'],
        classes=[c.removeprefix('j_') for c in s.meta['classes']], pool=s.members, member_luts=costs,
        estimated_circuit_luts=circuit(list(range(len(s.members)))), scores=s.digest(),
        runs=[dict(path=str(r.path.resolve()), sha256=r.checkpoint_sha256, label=r.label, legacy=r.legacy) for r in runs],
        **result, seconds=time.monotonic() - start, **provenance(where.get('device', 'cpu'))))
    return result
