"""Open a trained run: one of ours, or a NeuraLUT run made earlier with study.py.

Run directories are only ever read here.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from .data import SHA256, load, training_rows
from .models import COMMON_KEYS, architecture
from .models.ensemble import SHARED_KEYS, build
from .train import CHECKPOINT_FORMAT, evaluate, file_hash

LEGACY_TRAINING = ('epochs', 'batch_size', 'learning_rate', 'weight_decay', 'betas', 'period_epochs',
                   'aggregation', 'shuffle_seed', 'optimizer', 'schedule', 'loss')


def translate_legacy(c):
    """study.py configuration -> lutens configuration."""
    if c.get('family') != 'NeuraLUT-XS' or not (c['shared_input_layer'] and c['shared_output_layer']):
        raise ValueError('Not a hybrid NeuraLUT study run')
    keys = {*COMMON_KEYS, *SHARED_KEYS, *architecture('neuralut').keys}
    spec = dict({k: c[k] for k in keys}, architecture='neuralut')
    return dict(name=c['family'], layout='hybrid', specs=[spec] * c['ensemble_size'], seed=c['seed'],
                protocol=c['protocol'], smoke=c['smoke'], baseline=c['source'],
                training=dict({k: c[k] for k in LEGACY_TRAINING}, snapshot_every=c.get('snapshot_every', 0)))


@dataclass
class Run:
    path: Path            # the checkpoint file
    record: dict          # run.json as written
    config: dict          # always in lutens form
    checkpoint_sha256: str
    rows: dict            # hashes of the training and checkpoint rows
    dataset_sha256: str
    legacy: bool

    @property
    def label(self):
        c = self.config
        extra = '' if self.path.name == 'best.pt' else f'-{self.path.stem}'
        return f'{c["name"]}-n{len(c["specs"])}-s{c["seed"]}{extra}'

    def _saved(self):
        # weights_only refuses arbitrary pickled code.
        saved = torch.load(self.path, map_location='cpu', weights_only=True)
        if json.loads(saved['config']) != self.record['config']:
            raise ValueError(f'{self.path} was not written by the run described in run.json')
        if not self.legacy and saved.get('format') != CHECKPOINT_FORMAT:
            raise ValueError(f'{self.path} has format {saved.get("format")!r}')
        return saved

    def model(self, device='cpu'):
        m = build(self.config['specs'], self.config['seed'], self.config['layout'])
        m.load_state_dict(self._saved()['weights'], strict=True)
        return m.to(device).eval()

    def recorded_checkpoint(self):
        saved = self._saved()
        return json.loads(saved['validation' if self.legacy else 'checkpoint'])

    def check_protocol(self, protocol, smoke):
        """This checkpoint may only be scored on roles disjoint from what it was trained on."""
        if self.dataset_sha256 != SHA256:
            raise ValueError(f'{self.path} was trained on another dataset ({self.config["protocol"]})')
        if self.rows != training_rows(protocol, smoke):
            raise ValueError(f'{self.path} was trained or checkpointed on other rows than '
                             f'{protocol}{" (smoke)" if smoke else ""} expects, so scoring it there could leak')

    def verify(self, device='cpu', data_path=None):
        """Recompute the checkpoint-role metrics recorded during training."""
        c = self.config
        data = load(c['protocol'], ['checkpoint'], c['smoke'], data_path)['checkpoint']
        got = evaluate(self.model(device), data.x.to(device), data.y.to(device), c['training']['aggregation'])
        return got, self.recorded_checkpoint()


def open_run(path):
    """`path` is a run directory (its best.pt is used) or one checkpoint file inside it."""
    path = Path(path)
    if path.is_dir():
        path = path / 'best.pt'
    record = json.loads((path.parent / 'run.json').read_text())
    if record['status'] != 'complete':
        raise ValueError(f'{path.parent} is {record["status"]}, not complete')
    sha = file_hash(path)
    if path.name == 'best.pt' and sha != record['sha256']:
        raise ValueError(f'{path} changed after training')
    legacy = record.get('kind') != 'lutens-run'
    if legacy:
        config = translate_legacy(record['config'])
        rows = {k: record['active_rows'][k] for k in ('train', 'checkpoint')}
        dataset = record['data'].get('sha256')   # OpenML-era runs have only an md5: weights load, scoring is refused
    else:
        config, rows, dataset = record['config'], record['rows'], record['dataset']['sha256']
    return Run(path, record, config, sha, rows, dataset, legacy)
