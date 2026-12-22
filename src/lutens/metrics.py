"""Accuracy with fair credit for ties, plus the other study metrics."""
import math

import torch
from sklearn.metrics import roc_auc_score
from torch.nn.functional import cross_entropy


def tie_split_accuracy(scores, labels):
    """Fraction correct when a k-way tie at the top earns 1/k. Shape [rows, (members,) classes].

    Few-bit scores tie often. Plain argmax always picks the lowest class index, which rewards or
    punishes classes by their position.
    """
    if scores.ndim not in (2, 3) or labels.shape != (len(scores),) or not len(scores):
        raise ValueError('Expected nonempty [rows, (members,) classes] and row labels')
    top = scores == scores.amax(-1, keepdim=True)
    units = math.lcm(*range(1, scores.size(-1) + 1))   # integers keep equal totals exactly equal
    true = top[torch.arange(len(labels), device=labels.device), ..., labels]
    return ((true * (units // top.sum(-1))).sum(0).cpu().double() / (len(labels) * units))


def measure(logits, labels, codes=None):
    """`codes`: exact integer scores to detect ties with, when the combiner has them."""
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Nonfinite scores')
    n = logits.size(1)
    counts = torch.bincount(labels, minlength=n)
    if not counts.all():
        raise ValueError('Every class must occur in the evaluated rows')
    exact = logits if codes is None else codes
    pred = logits.argmax(1)
    correct = int((pred == labels).sum())
    return dict(rows=len(labels), tie_split_accuracy_pct=100 * tie_split_accuracy(exact, labels).item(),
                accuracy_pct=100 * correct / len(labels), correct=correct,
                loss=cross_entropy(logits, labels).item(),
                recall=(torch.bincount(labels[pred == labels], minlength=n) / counts).tolist(),
                macro_auc=float(roc_auc_score(labels.numpy(), logits.double().softmax(1).numpy(), multi_class='ovr')),
                ties=int(((exact == exact.amax(1, keepdim=True)).sum(1) > 1).sum()))
