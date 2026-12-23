"""The four control methods of the NeuraLUT study. test_select.py checks them against members.py."""
import itertools
import math
import random as _random

import torch

from . import selector



@selector('random')
def random(p, k, seed=0):
    """A random subset. Report the mean over many seeds, never the best one."""
    return _random.Random(seed).sample(range(p.n_members), p.n_members)[:k]


@selector('accuracy')
def accuracy(p, k):
    """The k members that are most accurate alone. Ties keep the lower position."""
    a = p.accuracy()
    return sorted(range(p.n_members), key=lambda i: (-a[i], i))[:k]


@selector('greedy')
def greedy(p, k):
    """Repeatedly drop the member whose removal hurts the combined loss least."""
    keep = list(range(p.n_members))
    while len(keep) > k:
        keep = min((keep[:j] + keep[j + 1:] for j in range(len(keep))), key=p.loss)
    return keep


@selector('exhaustive')
def exhaustive(p, k, limit=20000):
    """The subset with the lowest combined loss. Exact, but only feasible for small pools."""
    n = math.comb(p.n_members, k)
    if n > limit:
        raise ValueError(f'{n} subsets exceed the limit of {limit}')
    return min(map(list, itertools.combinations(range(p.n_members), k)), key=p.loss)

@selector('forward')
def forward(p,k):
    """Greedy forward selection: repeatedly adds the member that minimizes combined loss"""
    keep = []
    remaining = list(range(p.n_members)) 
    while len(keep) < k: 
        best_loss = float('inf')
        best_member = None

        for member in remaining: 
            loss = p.loss(keep + [member])
            if loss < best_loss:
                best_loss = loss
                best_member = member
        keep.append(best_member)
        remaining.remove(best_member)
    return keep

@selector('diversity')
def diversity(p, k):
    """Diversity based pruning: select members that are most different from each other"""
    from ..analyze import votes   # here, because analyze imports this package

    keep = []
    remaining = list(range(p.n_members))
    accuracies = p.accuracy()
    v = votes(p.scores)

    while len(keep) < k:
        best_member = None
        if not keep:
            best_member = max(remaining, key=lambda i: accuracies[i])
        else:
            best_diversity = float('-inf')
            for member in remaining:
                diversity_score = 0
                for other in keep:
                    agreement = torch.minimum(
                        v[:, member, :],
                        v[:, other, :]
                    ).sum(dim=1).mean().item()
                    diversity_score += 1 - agreement
                if diversity_score > best_diversity:
                    best_diversity = diversity_score
                    best_member = member
        keep.append(best_member)
        remaining.remove(best_member)
    return keep

# TODO: Error correlation-based pruning
# TODO: Double-fault pruning
# TODO: K-means clustering-based pruning
# TODO: Class-aware pruning
# TODO: Learned weight-based pruning