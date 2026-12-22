"""The CERNBox jet dataset, its versioned row roles, and the guard on held-out rows.

A protocol fixes which rows may be used for what. Roles in jsc-cernbox-v2:

  train       fit the scaler and the weights
  checkpoint  choose the epoch
  select      choose which members stay (first half of v1 "pruning")
  combine     fit weighted or stacked combiners (second half of v1 "pruning")
  explore     measure choices that are already frozen
  reserve, final_test   never readable from this package
"""
import functools
import hashlib
import json
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from .device import ROOT

SHA256 = 'a589f4dc6efd708a75ba423c41154cd085ac6de507c4aedade661de5e53ad78d'
TABLE, ROWS = 't_allpar_new', 986806
FEATURES = ('j_zlogz', 'j_c1_b0_mmdt', 'j_c1_b1_mmdt', 'j_c1_b2_mmdt', 'j_c2_b1_mmdt', 'j_c2_b2_mmdt',
            'j_d2_b1_mmdt', 'j_d2_b2_mmdt', 'j_d2_a1_b1_mmdt', 'j_d2_a1_b2_mmdt', 'j_m2_b1_mmdt',
            'j_m2_b2_mmdt', 'j_n2_b1_mmdt', 'j_n2_b2_mmdt', 'j_mass_mmdt', 'j_multiplicity')
CLASSES = ('j_g', 'j_q', 'j_w', 'j_z', 'j_t')
HELD_OUT = ('reserve', 'final_test')
PROTOCOLS = ('jsc-cernbox-v1', 'jsc-cernbox-v2')


class HeldOutError(ValueError):
    pass


class Split(NamedTuple):
    x: torch.Tensor     # scaled features
    y: torch.Tensor     # class indices, in CLASSES order
    rows: np.ndarray    # dataset row numbers


def dataset_path(path=None):
    """--data, else $LUTENS_JSC_CERNBOX, else runs/jsc_cernbox.h5 in this repository."""
    path = Path(path or os.environ.get('LUTENS_JSC_CERNBOX') or ROOT / 'runs/jsc_cernbox.h5')
    if not path.exists():
        raise FileNotFoundError(f'{path} not found. Pass --data or set LUTENS_JSC_CERNBOX.')
    return path


def row_hash(rows):
    return dict(n=len(rows), sha256=hashlib.sha256(np.asarray(rows).astype('<i8').tobytes()).hexdigest())


@functools.lru_cache(maxsize=None)
def _all_roles(protocol):
    """Row numbers of every role, held-out ones included. Only row numbers, never data."""
    if protocol not in PROTOCOLS:
        raise ValueError(f'Unknown protocol {protocol!r}, known: {PROTOCOLS}')
    pool, final_test = train_test_split(np.arange(ROWS), test_size=.2, random_state=42)
    order = pool[np.random.RandomState(43).permutation(len(pool))]
    checkpoint, pruning, explore, reserve, train = np.split(order, [32768, 65536, 98304, 163840])
    roles = dict(train=train, checkpoint=checkpoint, pruning=pruning, explore=explore,
                 reserve=reserve, final_test=final_test)
    if protocol == 'jsc-cernbox-v2':
        roles['select'], roles['combine'] = np.split(roles.pop('pruning'), 2)
    for rows in roles.values():
        rows.setflags(write=False)
    return roles


def manifest(protocol):
    return dict(protocol=protocol, dataset=f'CERNBox jvFd5MoWhGs1l5v {TABLE}', sha256=SHA256,
                encoding='zero-based table rows, ordered little-endian int64',
                roles={k: dict(row_hash(v), held_out=k in HELD_OUT) for k, v in _all_roles(protocol).items()})


def roles(protocol, smoke=False):
    """Development roles only. Smoke runs carve every role out of the first 5,120 training rows."""
    if json.loads((ROOT / f'protocols/{protocol}.json').read_text()) != manifest(protocol):
        raise ValueError(f'Rows computed for {protocol} differ from the committed manifest')
    full = {k: v for k, v in _all_roles(protocol).items() if k not in HELD_OUT}
    if not smoke:
        return full
    t = full['train']
    small = dict(train=t[:2048], checkpoint=t[2048:3072], explore=t[4096:5120])
    if protocol == 'jsc-cernbox-v1':
        return dict(small, pruning=t[3072:4096])
    return dict(small, select=t[3072:3584], combine=t[3584:4096])


def training_rows(protocol, smoke=False):
    """Hashes that decide whether a checkpoint may be scored on a protocol's other roles."""
    r = roles(protocol, smoke)
    return {k: row_hash(r[k]) for k in ('train', 'checkpoint')}


def read_rows(path, rows):
    """Features and labels of the requested rows, in the requested order. Held-out rows raise."""
    import h5py

    rows = np.asarray(rows)
    if not len(rows) or rows.dtype.kind not in 'iu' or len(np.unique(rows)) != len(rows):
        raise ValueError('Rows must be distinct integers')
    if rows.min() < 0 or rows.max() >= ROWS:
        raise ValueError('Row number out of range')
    held = _all_roles(PROTOCOLS[0])
    if np.isin(rows, np.concatenate([held[k] for k in HELD_OUT])).any():
        raise HeldOutError('Reserve or final-test rows requested')
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA256:
        raise ValueError(f'{path} is not the expected CERNBox file')
    order = np.argsort(rows, kind='stable')
    with h5py.File(path, 'r') as f:
        table = f[TABLE].fields([*FEATURES, *CLASSES])[rows[order]]
    onehot = np.stack([table[c] for c in CLASSES], 1)
    features = np.stack([table[c] for c in FEATURES], 1).astype('float32')
    if not (np.isfinite(features).all() and np.isin(onehot, (0, 1)).all() and (onehot.sum(1) == 1).all()):
        raise ValueError('Bad features or labels')
    x, y = np.empty_like(features), np.empty(len(rows), dtype='int64')
    x[order], y[order] = features, onehot.argmax(1)
    return x, y


def load(protocol, names, smoke=False, path=None):
    """{role: Split}. The scaler is always fitted on this protocol's training rows only."""
    if any(n in HELD_OUT for n in names):
        raise HeldOutError(f'{names}: held-out roles cannot be read from this package')
    available = roles(protocol, smoke)
    if set(names) - set(available):
        raise ValueError(f'{protocol} has roles {sorted(available)}, not {names}')
    wanted = ['train', *(n for n in names if n != 'train')]
    x, y = read_rows(dataset_path(path), np.concatenate([available[n] for n in wanted]))
    scaler = StandardScaler().fit(x[:len(available['train'])])
    out, start = {}, 0
    for n in wanted:
        part = slice(start, start + len(available[n]))
        start = part.stop
        if n in names:
            out[n] = Split(torch.from_numpy(scaler.transform(x[part])), torch.from_numpy(y[part]), available[n])
    return out
