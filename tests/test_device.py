"""CPU and CUDA agreement. The CUDA tests run only where PyTorch sees a GPU.

They cannot be bit-exact: they compare outputs within rounding and count differing codes.
"""
import re
import unittest
from unittest import mock

import torch
from torch.nn.functional import cross_entropy

from helpers import BASELINES, ROOT, archived, original, specs, synthetic, warmed
from lutens.device import provenance, setup
from lutens.models.ensemble import build
from lutens.train import codes_of

CUDA = torch.cuda.is_available()


def compare(test, name, layout, device):
    """Same weights on two devices: nearly equal codes, loss and gradients."""
    x, y = synthetic(2048, 7)
    out = []
    weights = warmed(build(specs(name, 1 if layout == 'single' else 3), 9, layout)).state_dict()
    for d in ('cpu', device):
        model = build(specs(name, 1 if layout == 'single' else 3), 9, layout)
        model.load_state_dict(weights)
        model.to(d)
        test.assertEqual({t.device.type for t in (*model.parameters(), *model.buffers())}, {d})
        model.eval()   # no dropout, whose random numbers differ between devices
        loss = cross_entropy(model(x.to(d)), y.to(d))
        loss.backward()
        grads = {n: p.grad.cpu() for n, p in model.named_parameters() if p.grad is not None}
        out.append((codes_of(model.member_scores(x.to(d)).detach(), model.score_format()).cpu(), loss.item(), grads))
    (c0, l0, g0), (c1, l1, g1) = out
    # A value on a rounding threshold may land one code away.
    test.assertLess((c0 != c1).double().mean().item(), 1e-3)
    test.assertAlmostEqual(l0, l1, places=3)
    test.assertEqual(set(g0), set(g1))
    for n in g0:
        torch.testing.assert_close(g0[n], g1[n], atol=2e-3, rtol=2e-2, msg=lambda m: f'{name} {n}: {m}')


class Device(unittest.TestCase):
    def test_auto_and_errors(self):
        self.assertEqual(setup('auto').type, 'cuda' if CUDA else 'cpu')
        with mock.patch('torch.cuda.is_available', return_value=False):
            self.assertEqual(setup('auto').type, 'cpu')   # never mps
            with self.assertRaises(RuntimeError):
                setup('cuda')
        with self.assertRaises(ValueError):
            setup('tpu')
        self.assertEqual(provenance('cpu')['device'], 'cpu')

    def test_no_hard_coded_devices(self):
        for path in (ROOT / 'src/lutens').rglob('*.py'):
            for line in path.read_text().splitlines():
                code = line.split('#')[0]
                self.assertIsNone(re.search(r"\.cuda\(\)|\.to\('cuda|device='cuda", code), f'{path}: {line}')

    def test_comparison_harness_on_cpu(self):
        setup('cpu')
        for name in BASELINES:
            compare(self, name, 'hybrid', 'cpu')


@unittest.skipUnless(CUDA, 'needs an NVIDIA GPU')
class Cuda(unittest.TestCase):
    def test_cpu_and_cuda_agree(self):
        setup('cuda')
        for name in BASELINES:
            for layout in ('hybrid', 'single'):
                with self.subTest(name=name, layout=layout):
                    compare(self, name, layout, 'cuda')

    def test_port_equals_original_on_cuda(self):
        """The unmodified original, with its .cuda() calls active, against the port on the same GPU."""
        setup('cuda')
        x, y = synthetic()
        for name in ('xxs-polylut', 'xs-polylut', 's-logicnets'):
            with self.subTest(name=name):
                old = original(name.split('-')[1], archived(name), 11, 2, x, y, steps=1, device='cuda')
                model = build(specs(name, 2), 11).to('cuda')
                self.assertTrue(all(torch.equal(v.cpu(), old['initial'][k]) for k, v in model.state_dict().items()))
                torch.testing.assert_close(model.eval()(x.cuda()).detach().cpu(), old['eval'])


if __name__ == '__main__':
    unittest.main()
