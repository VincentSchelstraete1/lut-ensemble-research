"""Read experiment files safely. Nothing in this package writes, and only these names are opened."""
import json
import math
import os
import threading
import time
from pathlib import Path

READABLE = {'run.json', 'epochs.jsonl', 'selection.json', 'selection.sha256', 'exploration.json', 'plan.json',
            'recipe.json', 'manifest.json', 'analysis.json', 'circuit.json', 'cost.json'}
HARDWARE_FOLDER = 'hardware'   # <runs>/hardware/*.json, or hardware*.json inside a run directory
MAX_DEPTH = 4


def is_hardware(path):
    return path.suffix == '.json' and (path.name.startswith('hardware') or path.parent.name == HARDWARE_FOLDER)


def allowed(path):
    """Checkpoints, datasets, row lists and score files are never opened."""
    return path.name in READABLE or is_hardware(path)


def clean(value):
    """Replace NaN and infinity by None. Browsers cannot parse them, and they are not measurements."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    return value


def parse_json(payload):
    return clean(json.loads(payload))


def parse_lines(payload):
    """(records, number of unreadable complete lines). A last line without a newline is still being written."""
    lines = payload.split(b'\n')
    rows, bad = [], 0
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            row = parse_json(line)
            if not isinstance(row, dict):
                raise ValueError('not an object')
            rows.append(row)
        except ValueError:
            bad += i < len(lines) - 1
    return rows, bad


class Reader:
    """Parsed files, reread only when they change. If a file is caught mid-write, the last good copy is used."""

    def __init__(self):
        self.cache = {}
        self.lock = threading.Lock()

    def get(self, path, parse):
        path = Path(path)
        if not allowed(path):
            raise PermissionError(f'The dashboard does not read {path.name}')
        with self.lock:
            slot = path, parse
            old = self.cache.get(slot)
            for attempt in range(2):
                try:
                    s = path.stat()
                    key = s.st_mtime_ns, s.st_size, s.st_ino
                    if old and old[0] == key:
                        return old[1]
                    value = parse(path.read_bytes())
                    self.cache[slot] = key, value
                    return value
                except FileNotFoundError:
                    self.cache.pop(slot, None)
                    return None
                except ValueError:
                    if attempt == 0:
                        time.sleep(.03)
            if old:
                return old[1]
            raise ValueError(f'{path.name} is not readable yet')

    def json(self, path):
        return self.get(path, parse_json)

    def lines(self, path):
        return self.get(path, parse_lines) or ([], 0)

    def bytes(self, path):
        return self.get(path, bytes)


def find(root):
    """Paths of all readable files below `root`."""
    root = Path(root)
    for folder, folders, names in os.walk(root):
        depth = len(Path(folder).relative_to(root).parts)
        folders[:] = sorted(d for d in folders if not d.startswith('.') and depth < MAX_DEPTH)
        for name in sorted(names):
            path = Path(folder, name)
            if allowed(path):
                yield path
