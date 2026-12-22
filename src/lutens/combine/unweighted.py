"""Sum and mean, the two published combiners. They always predict the same class."""
from . import Combiner, one_scale, register


def adder_tree_luts(members, classes):
    """About one LUT per result bit of every two-input adder. Real tools often do better."""
    if not one_scale(members):
        return None   # different scales need alignment hardware that nobody has designed yet
    widths, luts = [members[0]['bits']] * len(members), 0
    while len(widths) > 1:
        pairs = [max(p) + 1 for p in zip(widths[::2], widths[1::2])]
        luts += sum(pairs)
        widths = pairs + (widths[-1:] if len(widths) % 2 else [])
    return luts * classes


register(Combiner('sum', lambda s, params, members: s.sum(1), sums_codes=True, luts=adder_tree_luts))
register(Combiner('mean', lambda s, params, members: s.sum(1) / s.size(1), sums_codes=True, luts=adder_tree_luts))
