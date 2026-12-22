"""One training loop for every architecture, and the run directory it writes."""
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from .data import CLASSES, SHA256, load, training_rows
from .device import provenance
from .metrics import tie_split_accuracy
from .models.ensemble import build

NO_DECAY = ('bn', 'bias', 'learned_value')
CHECKPOINT_FORMAT = 'lutens-1'


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_optimizer(model, t):
    """AdamW. With weight decay, the name-based exclusions of the original training_methods.py.

    BatchNorm scales are named pre_transforms.N.weight, so despite 'bn' in the list the
    originals do decay them. That behaviour is kept.
    """
    params = model.parameters()
    if t['weight_decay']:
        groups = [[], []]
        for name, p in model.named_parameters():
            if p.requires_grad:
                groups[any(k in name for k in NO_DECAY)].append(p)
        params = [dict(params=groups[0]), dict(params=groups[1], weight_decay=0.)]
    return torch.optim.AdamW(params, lr=t['learning_rate'], betas=t['betas'], weight_decay=t['weight_decay'])


def combined(model, x, aggregation):
    scores = model(x)
    return scores / model.n_members if aggregation == 'mean' else scores


def codes_of(scores, score_format):
    """Exact integer codes behind [rows, members, classes] quantized scores."""
    scale = scores.new_tensor([f[0] for f in score_format]).view(1, -1, 1)
    offset = scores.new_tensor([f[1] for f in score_format]).view(1, -1, 1)
    raw = (scores - offset) / scale
    codes = raw.round()
    if (raw - codes).abs().max() > 1e-3:
        raise ValueError('Scores are not on the quantizer grid')
    return codes.to(torch.int32)


@torch.no_grad()
def evaluate(model, x, y, aggregation='sum', batch=1024):
    """Checkpoint-role metrics: tie-split accuracy, plain accuracy and loss."""
    model.eval()
    parts = [model.member_scores(b) for b in x.split(batch)]
    scores = torch.cat(parts)
    # Summing per batch, as in training, keeps results equal to the study script's bit for bit.
    logits = torch.cat([p.sum(1) for p in parts])
    if aggregation == 'mean':
        logits = logits / model.n_members
    if not torch.isfinite(logits).all():
        raise FloatingPointError('Nonfinite scores')
    same_scale = len(set(model.score_format())) == 1
    exact = codes_of(scores, model.score_format()).sum(1) if same_scale else logits
    correct = int((logits.argmax(1) == y).sum())
    return dict(correct=correct, n=len(y), accuracy=100 * correct / len(y),
                loss=cross_entropy(logits, y).item(),
                tie_split_accuracy_pct=100 * tie_split_accuracy(exact, y).item(),
                code_ties=int(((exact == exact.amax(1, keepdim=True)).sum(1) > 1).sum()))


def fit(model, t, train, checkpoint, out, config=None):
    """Train `model` in place on its own device. Keep the first epoch with the best checkpoint score.

    Takes any model, so fine-tuning a pruned one is fit(big.keep(ids), ...).
    """
    device = next(model.parameters()).device
    x, y, vx, vy = (a.to(device) for a in (train.x, train.y, checkpoint.x, checkpoint.y))
    size = t['batch_size']
    if len(x) % size == 1:
        raise ValueError('BatchNorm needs more than one row in the final batch')
    optimizer = make_optimizer(model, t)
    steps = (len(x) + size - 1) // size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=steps * t['period_epochs'])
    order_rng = torch.Generator().manual_seed(t['shuffle_seed'])   # CPU: same batches on every device
    best, start = -1, time.monotonic()
    for epoch in range(1, t['epochs'] + 1):
        model.train()
        losses, lr = [], optimizer.param_groups[0]['lr']
        for i in torch.randperm(len(x), generator=order_rng).split(size):
            i = i.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = cross_entropy(combined(model, x[i], t['aggregation']), y[i])
            loss.backward()
            optimizer.step()
            scheduler.step()
            losses.append((loss.detach(), len(i)))
        total = sum(v * n for v, n in zip(torch.stack([v for v, _ in losses]).tolist(), [n for _, n in losses]))
        if not total < float('inf'):
            raise FloatingPointError(f'Nonfinite loss in epoch {epoch}')
        metrics = evaluate(model, vx, vy, t['aggregation'])
        row = dict(epoch=epoch, train_loss=total / len(y), checkpoint=metrics, lr=lr,
                   seconds=time.monotonic() - start)
        with (out / 'epochs.jsonl').open('a') as f:
            print(json.dumps(row), file=f)
        print(f'epoch {epoch}/{t["epochs"]}  loss {row["train_loss"]:.4f}  checkpoint '
              f'{metrics["tie_split_accuracy_pct"]:.2f}%  {row["seconds"]:.0f}s', flush=True)
        if metrics['tie_split_accuracy_pct'] > best:
            best = metrics['tie_split_accuracy_pct']
            torch.save(dict(format=CHECKPOINT_FORMAT, epoch=epoch, config=json.dumps(config),
                            weights={k: v.cpu() for k, v in model.state_dict().items()},
                            checkpoint=json.dumps(metrics)), out / 'best.pt')
        # best-eNNNN.pt is what a run of NNNN epochs would have selected.
        if t.get('snapshot_every') and epoch % t['snapshot_every'] == 0:
            shutil.copyfile(out / 'best.pt', out / f'best-e{epoch:04d}.pt')
    return time.monotonic() - start


def train_run(config, out, device, data_path=None):
    """Train from scratch into a new directory `out` and return its record."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    record = dict(kind='lutens-run', status='running', config=config, **provenance(device),
                  dataset=dict(sha256=SHA256, classes=list(CLASSES)),
                  rows=training_rows(config['protocol'], config['smoke']),
                  selection='first epoch with the highest checkpoint-role tie-split accuracy')
    dump(out / 'run.json', record)
    try:
        data = load(config['protocol'], ['train', 'checkpoint'], config['smoke'], data_path)
        model = build(config['specs'], config['seed'], config['layout']).to(device)
        seconds = fit(model, config['training'], data['train'], data['checkpoint'], out, config)
        saved = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
        n = len(data['train'].y)
        updates = config['training']['epochs'] * -(-n // config['training']['batch_size'])
        record.update(status='complete', best_epoch=saved['epoch'], checkpoint=json.loads(saved['checkpoint']),
                      sha256=file_hash(out / 'best.pt'),
                      cost=dict(train_seconds=seconds, updates=updates,
                                member_examples=n * config['training']['epochs'] * model.n_members,
                                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    except BaseException as error:
        record.update(status='failed', error=repr(error))
        raise
    finally:
        dump(out / 'run.json', record)
    return record
