"""The framework's models against the unmodified original code, bit for bit on the CPU."""
import unittest

import torch
from torch.nn.functional import cross_entropy

from helpers import BASELINES, ROOT, archived, equal, original, specs, synthetic
from lutens.device import setup
from lutens.models.ensemble import build
from lutens.models.tables import use_tables
from lutens.train import make_optimizer

STEPS = 5


class Comparison:
    """Shared by the two classes below, which run in parallel."""

    @classmethod
    def setUpClass(cls):
        setup('cpu')
        cls.x, cls.y = synthetic()

    def train(self, model, config, seed):
        opt = make_optimizer(model, dict(weight_decay=config['weight_decay'], betas=[.5, .999],
                                         learning_rate=config['learning_rate']))
        torch.manual_seed(seed + 1)
        model.train()
        losses, grads = [], None
        for _ in range(STEPS):
            opt.zero_grad()
            loss = cross_entropy(model(self.x), self.y)
            loss.backward()
            grads = grads or {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
            opt.step()
            losses.append(loss.item())
        return losses, grads

    def check(self, name, members, rename=lambda k: k):
        arch, config, seed = name.split('-')[1], archived(name), 1101
        config['shared_output_bitwidth'] = specs(name, 1)[0]['shared_output_bitwidth']
        old = original(arch, config, seed, members, self.x, self.y, STEPS)
        model = build(specs(name, members or 1), seed, 'hybrid' if members else 'single')
        names = lambda d: {rename(k): v for k, v in d.items()}
        equal(self, names(model.state_dict()), old['initial'], 'initial weights')
        self.assertTrue(torch.equal(model.eval()(self.x), old['eval']))
        losses, grads = self.train(model, config, seed)
        self.assertEqual(losses, old['losses'])
        equal(self, names(grads), old['grads'], 'first gradients')
        equal(self, names(model.state_dict()), old['final'], 'trained weights')
        self.assertTrue(torch.equal(model.eval()(self.x), old['trained_eval']))


class HybridOriginals(Comparison, unittest.TestCase):
    def test_hybrid_ensembles(self):
        for name in BASELINES:
            for members in (1, 3):
                with self.subTest(name=name, members=members):
                    self.check(name, members)


class SingleOriginals(Comparison, unittest.TestCase):
    def test_single_networks(self):
        for name in BASELINES:
            with self.subTest(name=name):
                self.check(name, 0, lambda k: k.removeprefix('network.'))


class ArchivedWeights(unittest.TestCase):
    """Trained weights published by the authors load strictly and give the original outputs."""

    def compare(self, name, folder, members, layout):
        setup('cpu')
        arch = name.split('-')[1]
        ckpt = torch.load(ROOT / 'reference' / arch / 'archived' / folder / 'best_accuracy.pth',
                          map_location='cpu')
        weights = ckpt['model_dict']
        x, y = synthetic(4096, 1)
        old = original(arch, dict(archived(name)), 1, members, x, y, weights=weights)
        model = build(specs(name, 1), 1, layout)
        mine = {f'network.{k}': v for k, v in weights.items()} if layout == 'single' else weights
        model.load_state_dict(mine, strict=True)
        got = model.eval()(x).detach()
        self.assertTrue(torch.equal(got, old['eval']))
        self.assertGreater(len(got.argmax(1).unique()), 1)
        return model

    def test_logicnets_hybrid(self):
        self.compare('s-logicnets', 'input_quants/small_inpq_6_2_ensemble_size1_seed1', 1, 'hybrid')

    def test_logicnets_single(self):
        self.compare('s-logicnets', 'jscs_synth_test', 0, 'single')

    def test_polylut_xxs_single(self):
        self.compare('xxs-polylut', 'single_model_results/jsc_xxs', 0, 'single')

    def test_polylut_xs_single(self):
        self.compare('xs-polylut', 'single_model_results/jsc_xs', 0, 'single')


class Tables(unittest.TestCase):
    """Lookup tables reproduce the network's quantized outputs exactly."""

    def test_tables(self):
        setup('cpu')
        x, y = synthetic(256, 3)
        for name in BASELINES:
            for layout, members in (('hybrid', 2), ('single', 1)):
                with self.subTest(name=name, layout=layout):
                    model = build(specs(name, members), 5, layout)
                    model.train()(x)   # move BatchNorm statistics off their defaults
                    model.eval()
                    scores = model.member_scores(x)
                    fmt = model.score_format()
                    codes = torch.stack([(scores[:, i] - o) / s for i, (s, o, _) in enumerate(fmt)], 1).round()
                    table = use_tables(model).member_scores(x)
                    self.assertTrue(torch.equal(table, codes))


if __name__ == '__main__':
    unittest.main()
