"""One training loop for every architecture."""
import torch

NO_DECAY = ('bn', 'bias', 'learned_value')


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
