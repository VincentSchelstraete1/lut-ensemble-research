"""The four control methods of the NeuraLUT study. test_select.py checks them against members.py."""
import itertools
import math
import random as _random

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
