"""Reference code is unchanged, and configs match the archived files they cite."""
import subprocess
import unittest

from helpers import BASELINES, ROOT, archived
from lutens.config import read_baseline, run_config


def tree(ref):
    p = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', ref], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else None


class Frozen(unittest.TestCase):
    def test_study_code_and_library(self):
        if not tree('source/study'):
            self.skipTest('history not available')
        p = subprocess.run(['git', '-C', str(ROOT), 'diff', '--stat', 'source/study', '--', 'src/logicnets',
                            'examples', 'evidence'], capture_output=True, text=True)
        self.assertEqual(p.stdout, '')

    def test_reference_sources(self):
        for arch, commit in (('logicnets', 'source/logicnets'), ('polylut', 'source/polylut')):
            if not tree(commit):
                self.skipTest('history not available')
            self.assertEqual(tree(f'HEAD:reference/{arch}/src/logicnets'), tree(f'{commit}:src/logicnets'))
            for name in ('models', 'ensemble', 'training_methods'):
                self.assertEqual(tree(f'HEAD:reference/{arch}/jet_substructure/{name}.py'),
                                 tree(f'{commit}:examples/jet_substructure/{name}.py'))


class Configs(unittest.TestCase):
    def test_match_archive(self):
        for name, path in BASELINES.items():
            with self.subTest(name=name):
                b, a = read_baseline(path), archived(name)
                for k, v in b['model'].items():
                    if k != 'architecture':
                        self.assertEqual(v, a[k], k)
                t = b['training']
                self.assertEqual((t['batch_size'], t['learning_rate'], t['weight_decay'], t['archived_epochs']),
                                 (a['batch_size'], a['learning_rate'], a['weight_decay'], a['epochs']))
                self.assertTrue(a['shared_input_layer'] and a['shared_output_layer'])

    def test_rejects(self):
        path = BASELINES['xs-neuralut']
        for bad in (dict(members=0), dict(epochs=0), dict(layout='single', members=2), dict(aggregation='max')):
            with self.assertRaises(ValueError):
                run_config(path, **dict(dict(members=2, seed=1, epochs=1), **bad))


if __name__ == '__main__':
    unittest.main()
