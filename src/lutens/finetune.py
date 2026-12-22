"""Continue training the members that a frozen choice kept.

The result is an ordinary run directory, with its own weights in best.pt. `config['start']` says which
trained ensemble, members and selection it came from. The source run is only read.
"""
import math

from .config import RECIPE
from .experiment import PROTOCOL, frozen
from .runs import open_run
from .train import train_run


def finetune_config(experiment, selector, keep, epochs, learning_rate):
    """The run configuration and the pruned model it starts from."""
    if epochs < 1 or not (math.isfinite(learning_rate) and learning_rate > 0):
        raise ValueError('epochs and the learning rate must be positive')
    f, lock = frozen(experiment)
    if len(f['runs']) != 1:
        raise ValueError('Only members of one trained ensemble can be trained on together')
    if f['combiner'] != 'sum':
        raise ValueError(f'Training sums the members, but this choice was made for {f["combiner"]!r}')
    found = [c for c in f['choices'] if (c['selector'], c['keep']) == (selector, keep)]
    if not found:
        raise ValueError(f'{experiment} has no choice {selector!r} that keeps {keep}. It has '
                         f'{sorted({(c["selector"], c["keep"]) for c in f["choices"]})}')
    source = open_run(f['runs'][0]['path'])
    if source.checkpoint_sha256 != f['runs'][0]['sha256']:
        raise ValueError('The checkpoint changed after selection')
    source.check_protocol(PROTOCOL, f['smoke'])   # the same training rows, so no later role leaks in
    c, t = source.config, source.config['training']
    kept = [int(m.split(':')[1]) for m in found[0]['members']]
    n = len(c['specs'])
    # A name of its own keeps these runs apart from ensembles that were trained at this size from scratch.
    name = f'{c["name"]} {f"{n} to {keep} {selector}" if keep < n else f"{n}"} +{epochs} epochs lr {learning_rate:g}'
    config = dict(
        name=name, layout=c['layout'], specs=[c['specs'][i] for i in kept], seed=c['seed'], protocol=PROTOCOL,
        smoke=f['smoke'], baseline=c['baseline'],
        # One cosine from the given rate to zero. Batches come in a new order, equal for equal seeds and rows.
        training=dict(RECIPE, epochs=epochs, period_epochs=epochs, batch_size=t['batch_size'],
                      learning_rate=learning_rate, weight_decay=t['weight_decay'], aggregation=t['aggregation'],
                      shuffle_seed=c['seed'] + 20000, snapshot_every=0),
        start=dict(checkpoint_sha256=source.checkpoint_sha256, run=str(source.path.resolve()), label=source.label,
                   trained_members=n, trained_epochs=t['epochs'], kept_members=kept, selector=selector,
                   selection_sha256=lock))
    return config, source.model().keep(kept)


def finetune(experiment, selector, keep, epochs, learning_rate, out, device, data_path=None):
    config, model = finetune_config(experiment, selector, keep, epochs, learning_rate)
    return train_run(config, out, device, data_path, start=model)
