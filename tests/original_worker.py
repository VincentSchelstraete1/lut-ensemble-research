"""Run one ORIGINAL implementation from reference/ (or the frozen NeuraLUT study model).

Runs in its own process because all three projects call their library `logicnets`. The original
files are not edited. Two things are replaced at run time: `pyverilator`, which is imported but
unused here, and Tensor.cuda(), which does nothing when --device cpu is asked for.

Usage: original_worker.py ARCH REQUEST.pt RESULT.pt
"""
import random
import sys
import types
from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import cross_entropy

ROOT = Path(__file__).resolve().parents[1]


def main(arch, request, result):
    if arch == 'neuralut':
        paths = [ROOT / 'src', ROOT / 'examples/jet_substructure']
    else:
        paths = [ROOT / 'reference' / arch / 'src', ROOT / 'reference' / arch / 'jet_substructure']
    sys.path[:0] = map(str, paths)
    sys.modules['pyverilator'] = types.SimpleNamespace(PyVerilator=None)
    r = torch.load(request)
    device = r['device']
    if device == 'cpu':
        torch.Tensor.cuda = lambda self, *a, **k: self
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    import logicnets.nn
    from ensemble import AveragingJetNeqModel
    from models import JetSubstructureNeqModel
    assert paths[0] in Path(logicnets.nn.__file__).parents, logicnets.nn.__file__

    c = dict(r['config'], gpu=device == 'cuda')
    random.seed(r['seed']), np.random.seed(r['seed']), torch.manual_seed(r['seed'])
    model = AveragingJetNeqModel(c, r['members']) if r['members'] else JetSubstructureNeqModel(c)
    if r.get('weights') is not None:
        model.load_state_dict(r['weights'], strict=True)
    model = model.to(device)
    out = dict(initial={k: v.cpu().clone() for k, v in model.state_dict().items()})
    x, y = r['x'].to(device), r['y'].to(device)
    out['eval'] = model.eval()(x).detach().cpu()
    if r['steps']:
        # Parameter groups exactly as in the original training_methods.py.
        groups = [[], []]
        for name, p in model.named_parameters():
            if p.requires_grad:
                groups[any(k in name for k in ('bn', 'bias', 'learned_value'))].append(p)
        opt = torch.optim.AdamW([dict(params=groups[0], weight_decay=c['weight_decay']),
                                 dict(params=groups[1], weight_decay=0.)],
                                lr=c['learning_rate'], betas=(.5, .999), weight_decay=c['weight_decay'])
        torch.manual_seed(r['seed'] + 1)   # the same dropout masks in both implementations
        model.train()
        losses = []
        for step in range(r['steps']):
            opt.zero_grad()
            loss = cross_entropy(model(x), y)
            loss.backward()
            if step == 0:
                out['grads'] = {n: p.grad.cpu().clone() for n, p in model.named_parameters() if p.grad is not None}
            opt.step()
            losses.append(loss.item())
        out['losses'] = losses
        out['final'] = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        out['trained_eval'] = model.eval()(x).detach().cpu()
    torch.save(out, result)


if __name__ == '__main__':
    main(*sys.argv[1:])
