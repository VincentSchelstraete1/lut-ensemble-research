"""One training loop for every architecture, and the run directory it writes.

While a run is unfinished, `last.pt` holds everything needed to continue after its latest epoch:
weights, optimizer, schedule and the state of every random generator in use. On the same machine a
resumed run is therefore equal to an uninterrupted one. The file is deleted when the run is complete.

A fine-tuning run also holds `start.pt`, the pruned weights it began with. See finetune.py.
"""
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

import torch
from torch.nn.functional import cross_entropy

from .data import CLASSES, SHA256, load, training_rows
from .device import provenance, training_code
from .metrics import tie_split_accuracy
from .models.ensemble import build

NO_DECAY = ('bn', 'bias', 'learned_value')
CHECKPOINT_FORMAT = 'lutens-1'
RESUME_FORMAT = 'lutens-resume-1'
WARM_UP_EPOCHS = 1
# A continued run must match these parts of its record, or the result would mix two setups.
SAME_TO_RESUME = ('device', 'threads', 'machine', 'versions', 'training_code_sha256')


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + '\n')


def replace_file(path, write):
    """Write a new version beside `path`, then swap it in, so a crash leaves the old or the new one."""
    new = Path(f'{path}.new')
    with new.open('wb') as f:
        write(f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(new, path)


def save_record(out, record):
    """Write run.json. Its order is kept, so a resumed run writes the same configuration text into best.pt."""
    text = json.dumps(record, indent=2, allow_nan=False) + '\n'
    replace_file(out / 'run.json', lambda f: f.write(text.encode()))


@contextlib.contextmanager
def only_process(folder, patience=2.):
    """Hold a lock on a folder. The system releases it when the process ends, however it ends.

    `patience` in seconds outlasts the instant in which in_use() holds the lock to look.
    """
    end = time.monotonic() + patience
    fd = os.open(folder, os.O_RDONLY)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= end:
                    raise RuntimeError(f'{folder} is in use by another process') from None
                time.sleep(.05)
        yield
    finally:
        os.close(fd)


def in_use(folder):
    try:
        with only_process(folder, patience=0):
            return False
    except RuntimeError:
        return True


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


def save_state(path, epoch, best, seconds, model, optimizer, scheduler, order_rng):
    device = next(model.parameters()).device
    # Plain numbers go in as JSON, which keeps them exact: the safe loader of this PyTorch cannot read them.
    numbers = dict(best=best, seconds=seconds, scheduler=scheduler.state_dict(),
                   groups=optimizer.state_dict()['param_groups'])
    state = dict(format=RESUME_FORMAT, epoch=epoch, numbers=json.dumps(numbers), model=model.state_dict(),
                 optimizer=optimizer.state_dict()['state'], order_rng=order_rng.get_state(),
                 torch_rng=torch.get_rng_state(),   # PolyLUT's dropout on the CPU
                 cuda_rng=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)
    replace_file(path, lambda f: torch.save(state, f))


def load_state(path, out, model, optimizer, scheduler, order_rng):
    """Put a run back to the end of its last saved epoch and drop anything written after it."""
    s = torch.load(path, map_location='cpu', weights_only=True)
    if s['format'] != RESUME_FORMAT:
        raise ValueError(f'{path} has format {s["format"]!r}')
    model.load_state_dict(s['model'], strict=True)
    numbers = json.loads(s['numbers'])
    optimizer.load_state_dict(dict(state=s['optimizer'], param_groups=numbers['groups']))
    scheduler.load_state_dict(numbers['scheduler'])
    order_rng.set_state(s['order_rng'])
    torch.set_rng_state(s['torch_rng'])
    if s['cuda_rng'] is not None:
        torch.cuda.set_rng_state(s['cuda_rng'], next(model.parameters()).device)
    lines = (out / 'epochs.jsonl').read_bytes().splitlines(keepends=True)[:s['epoch']]
    if len(lines) != s['epoch'] or json.loads(lines[-1])['epoch'] != s['epoch']:
        raise ValueError(f'{out}/epochs.jsonl does not reach epoch {s["epoch"]}, so this run cannot be continued')
    replace_file(out / 'epochs.jsonl', lambda f: f.write(b''.join(lines)))
    return s['epoch'], numbers['best'], numbers['seconds']


def fit(model, t, train, checkpoint, out, config=None, resume=False):
    """Train `model` in place on its own device. Keep the first epoch with the best checkpoint score.

    Takes any model, so fine-tuning a pruned one is fit(big.keep(ids), ...).
    With `resume`, continue from out/last.pt if there is one.
    """
    out = Path(out)
    device = next(model.parameters()).device
    x, y, vx, vy = (a.to(device) for a in (train.x, train.y, checkpoint.x, checkpoint.y))
    size = t['batch_size']
    if len(x) % size == 1:
        raise ValueError('BatchNorm needs more than one row in the final batch')
    optimizer = make_optimizer(model, t)
    steps = (len(x) + size - 1) // size
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=steps * t['period_epochs'])
    order_rng = torch.Generator().manual_seed(t['shuffle_seed'])   # CPU: same batches on every device

    def train_epoch(epoch, rng):
        model.train()
        losses = []
        for i in torch.randperm(len(x), generator=rng).split(size):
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
        return total / len(y)

    done, best, before, last = 0, -1, 0., out / 'last.pt'
    if resume and last.exists():
        # Brevitas compiles its quantizers. A new process runs them uncompiled at first, with other rounding
        # in the last bit. Replaying the start warms the compiler up as in the first process. Its effect on
        # the weights is then overwritten.
        replay = torch.Generator().manual_seed(t['shuffle_seed'])
        for epoch in range(1, WARM_UP_EPOCHS + 1):
            train_epoch(epoch, replay)
            evaluate(model, vx, vy, t['aggregation'])
        done, best, before = load_state(last, out, model, optimizer, scheduler, order_rng)
    elif resume:   # stopped during its first epoch
        (out / 'epochs.jsonl').unlink(missing_ok=True)
    start = time.monotonic() - before
    for epoch in range(done + 1, t['epochs'] + 1):
        lr = optimizer.param_groups[0]['lr']
        train_loss = train_epoch(epoch, order_rng)
        metrics = evaluate(model, vx, vy, t['aggregation'])
        row = dict(epoch=epoch, train_loss=train_loss, checkpoint=metrics, lr=lr,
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
        # Last, so that everything up to this epoch is already on disk.
        save_state(last, epoch, best, time.monotonic() - start, model, optimizer, scheduler, order_rng)
    return time.monotonic() - start


def train_run(config, out, device, data_path=None, start=None):
    """Train into a new directory `out` and return its record: from scratch, or from the weights of the model `start`."""
    out = Path(out)
    if (start is None) == ('start' in config):
        raise ValueError('A model to start from and its description belong together')
    if out.exists():
        raise FileExistsError(f'{out} exists. To continue a stopped run: lutens resume {out}')
    record = dict(kind='lutens-run', status='running', config=config, **provenance(device),
                  training_code_sha256=training_code(), dataset=dict(sha256=SHA256, classes=list(CLASSES)),
                  rows=training_rows(config['protocol'], config['smoke']),
                  selection='first epoch with the highest checkpoint-role tie-split accuracy')
    out.mkdir(parents=True)
    with only_process(out):
        if start is not None:
            torch.save({k: v.cpu() for k, v in start.state_dict().items()}, out / 'start.pt')
            record['start_sha256'] = file_hash(out / 'start.pt')
        save_record(out, record)
        return _train(record, out, device, data_path, resume=False)


def resume_run(out, device, data_path=None):
    """Continue a stopped run of `train_run` with the settings in its own record."""
    out = Path(out)
    with only_process(out):
        record = json.loads((out / 'run.json').read_text())
        if record.get('kind') != 'lutens-run' or 'training_code_sha256' not in record:
            raise ValueError(f'{out} was not started by a version of lutens that can resume')
        if record['status'] == 'complete':
            raise ValueError(f'{out} is already complete')
        now = dict(provenance(device), training_code_sha256=training_code())
        differs = {k: (record.get(k), now.get(k)) for k in SAME_TO_RESUME if record.get(k) != now.get(k)}
        gpus = [((r.get('gpu') or {}).get('name'), (r.get('gpu') or {}).get('driver')) for r in (record, now)]
        if gpus[0] != gpus[1]:
            differs['gpu'] = tuple(gpus)
        if differs:
            raise ValueError(f'{out} cannot be continued exactly, because this changed (then, now): {differs}')
        if record['rows'] != training_rows(record['config']['protocol'], record['config']['smoke']):
            raise ValueError(f'{out} was started on other rows')
        rows = (out / 'epochs.jsonl').read_bytes().count(b'\n') if (out / 'epochs.jsonl').exists() else 0
        record.setdefault('resumed', []).append(dict(
            after_epoch=rows if (out / 'last.pt').exists() else 0, stopped_as=record['status'], error=record.pop('error', None),
            **{k: now.get(k) for k in ('commit', 'dirty', 'command', 'gpu') if k in now}))
        record['status'] = 'running'
        save_record(out, record)
        return _train(record, out, device, data_path, resume=True)


def _train(record, out, device, data_path, resume):
    config = record['config']
    try:
        data = load(config['protocol'], ['train', 'checkpoint'], config['smoke'], data_path)
        model = build(config['specs'], config['seed'], config['layout']).to(device)
        if 'start' in config:
            if file_hash(out / 'start.pt') != record['start_sha256']:
                raise ValueError(f'{out}/start.pt changed after this run was started')
            model.load_state_dict(torch.load(out / 'start.pt', map_location='cpu', weights_only=True), strict=True)
            record['start_checkpoint'] = evaluate(model, data['checkpoint'].x.to(device), data['checkpoint'].y.to(device),
                                                  config['training']['aggregation'])
        seconds = fit(model, config['training'], data['train'], data['checkpoint'], out, config, resume)
        saved = torch.load(out / 'best.pt', map_location='cpu', weights_only=True)
        n = len(data['train'].y)
        updates = config['training']['epochs'] * -(-n // config['training']['batch_size'])
        record.update(status='complete', best_epoch=saved['epoch'], checkpoint=json.loads(saved['checkpoint']),
                      sha256=file_hash(out / 'best.pt'),
                      cost=dict(train_seconds=seconds, updates=updates,
                                member_examples=n * config['training']['epochs'] * model.n_members,
                                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)))
    except BaseException as error:
        # Inside a compiled quantizer, PyTorch wraps the interruption in an error of its own.
        record.update(status='failed', error='interrupted' if 'KeyboardInterrupt' in repr(error) else repr(error))
        raise
    finally:
        save_record(out, record)
    (out / 'last.pt').unlink()
    return record
