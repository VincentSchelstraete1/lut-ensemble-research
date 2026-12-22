"""Hardware reports. None means unknown and is never replaced by 0.

estimate.py computes rough LUT counts from a model. vivado.py reads real tool reports.

    @backend('my_flow')
    def my_flow(model, positions, combiner):
        ...
        return HardwareReport(...)      # for the ensemble keeping only `positions`

Add a file to this folder to add a backend, and see docs/DEVELOPER_GUIDE.md.
"""
import importlib
import json
import pkgutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

STAGES = ('estimated', 'synthesized', 'placed_and_routed')
SCOPES = ('circuit', 'component')
NUMBERS = ('luts', 'flip_flops', 'dsps', 'brams', 'latency_cycles', 'latency_ns', 'fmax_mhz',
           'throughput_per_s')
BACKENDS = {}


@dataclass
class HardwareReport:
    stage: str                             # how the numbers were obtained
    scope: str                             # a complete circuit, or one part that must not be added up
    source: str                            # estimation method, or tool version
    luts: Optional[float] = None
    flip_flops: Optional[float] = None
    dsps: Optional[float] = None
    brams: Optional[float] = None
    latency_cycles: Optional[int] = None
    latency_ns: Optional[float] = None
    fmax_mhz: Optional[float] = None
    throughput_per_s: Optional[float] = None
    part: Optional[str] = None             # FPGA part, required for tool results
    clock_period_ns: Optional[float] = None
    components: dict = field(default_factory=dict)   # name -> LUTs or None, e.g. encoding, members, combiner
    functionally_verified: bool = False    # True only after the RTL matched the model bit for bit
    notes: list = field(default_factory=list)
    files: dict = field(default_factory=dict)        # report file -> SHA-256

    def __post_init__(self):
        if self.stage not in STAGES or self.scope not in SCOPES:
            raise ValueError(f'stage must be one of {STAGES} and scope one of {SCOPES}')
        for name in NUMBERS:
            v = getattr(self, name)
            if v is not None and not 0 <= v < float('inf'):
                raise ValueError(f'{name}={v}: use None for unknown values')
        if self.stage != 'estimated' and not (self.part and self.files):
            raise ValueError('Tool results need the FPGA part and the report files they came from')

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + '\n')

    @staticmethod
    def load(path):
        return HardwareReport(**json.loads(Path(path).read_text()))


def backend(name):
    def add(function):
        if name in BACKENDS:
            raise ValueError(f'Hardware backend {name!r} is already registered')
        BACKENDS[name] = function
        return function
    return add


for _module in pkgutil.iter_modules(__path__):
    importlib.import_module(f'{__name__}.{_module.name}')
