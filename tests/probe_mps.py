"""Experimental: how far is Apple MPS from the CPU? Not part of the test suite. See docs/DEVICES.md.

Usage: python tests/probe_mps.py
"""
import time

import torch
from torch.nn.functional import cross_entropy

from helpers import BASELINES, specs, synthetic, warmed
from lutens.device import setup
from lutens.models.ensemble import build
from lutens.train import codes_of, make_optimizer

setup('mps')
x, y = synthetic(1024, 7)
for name in BASELINES:
    base = warmed(build(specs(name, 4), 9))
    out = {}
    for d in ('cpu', 'mps'):
        try:
            m = build(specs(name, 4), 9)
            m.load_state_dict(base.state_dict())
            m.to(d).eval()
            loss = cross_entropy(m(x.to(d)), y.to(d))
            loss.backward()
            grads = torch.cat([p.grad.cpu().flatten() for p in m.parameters() if p.grad is not None])
            codes = codes_of(m.member_scores(x.to(d)).detach().cpu(), m.score_format())
            o = make_optimizer(m, dict(weight_decay=0, learning_rate=1e-3, betas=[.5, .999]))
            m.train()
            start = None
            for i in range(25):
                if i == 5:
                    loss_value, start = l.item(), time.monotonic()
                o.zero_grad()
                l = cross_entropy(m(x.to(d)), y.to(d))
                l.backward()
                o.step()
            l.item()
            out[d] = codes, loss.item(), grads, (time.monotonic() - start) / 20 * 1000
        except Exception as e:
            print(f'{name:12s} {d}: FAILED {type(e).__name__}: {str(e)[:200]}')
    if len(out) == 2:
        (c0, l0, g0, t0), (c1, l1, g1, t1) = out['cpu'], out['mps']
        print(f'{name:12s} differing codes {100 * (c0 != c1).double().mean():.3f}%  loss {l0:.5f} vs {l1:.5f}  '
              f'relative gradient error {(g0 - g1).norm() / g0.norm():.2e}  ms/step cpu {t0:.0f} mps {t1:.0f}')
