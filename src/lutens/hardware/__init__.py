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
    # Parts of a circuit. They explain an estimate. A tool optimizes across parts, so measured parts
    # need not add up to the measured circuit, and only the numbers above describe the circuit.
    components: dict = field(default_factory=dict)            # name -> LUTs or None
    component_flip_flops: dict = field(default_factory=dict)  # name -> flip-flops or None
    members: list = field(default_factory=list)      # per kept member: position, architecture, luts, flip_flops
    includes: list = field(default_factory=list)     # what the circuit numbers cover
    excludes: list = field(default_factory=list)     # what they leave out
    functionally_verified: bool = False    # True only after the RTL matched the model bit for bit
    notes: list = field(default_factory=list)
    files: dict = field(default_factory=dict)        # report file -> SHA-256
    circuit: dict = field(default_factory=dict)      # which design: checkpoint, kept members, hash of circuit.v

    def __post_init__(self):
        if self.stage not in STAGES or self.scope not in SCOPES:
            raise ValueError(f'stage must be one of {STAGES} and scope one of {SCOPES}')
        for name in NUMBERS:
            v = getattr(self, name)
            if v is not None and not 0 <= v < float('inf'):
                raise ValueError(f'{name}={v}: use None for unknown values')
        if self.stage != 'estimated' and not (self.part and self.files):
            raise ValueError('Tool results need the FPGA part and the report files they came from')

    def text(self):
        """For people: the complete circuit first, its parts apart from it."""
        show = lambda v: 'unknown' if v is None else f'{v:,.0f}' if v == int(v) or v > 100 else f'{v:,.2f}'
        what = 'COMPLETE CIRCUIT' if self.scope == 'circuit' else 'ONE PART, not a complete circuit'
        lines = [f'{what} | {self.stage.replace("_", " ")} | {self.source}']
        lines += [f'  {name:18}{show(getattr(self, name)):>12}' for name in NUMBERS]
        lines += [f'  {k:18}{", ".join(v)}' for k, v in (('includes', self.includes), ('excludes', self.excludes)) if v]
        lines += [f'  {"RTL matches model":18}{"yes, in simulation" if self.functionally_verified else "not checked"}']
        if self.components or self.members:
            lines += ['', 'PARTS | to explain the circuit, never to compare with complete circuits']
        header = lambda title: f'  {title:26}{"LUTs":>10}{"flip-flops":>12}'
        if self.components:
            lines.append(header('By function'))
        for name in dict.fromkeys((*self.components, *self.component_flip_flops)):
            # A part listed for only one of the two resources is not measured for the other.
            cells = [show(d[name]) if name in d else '-' for d in (self.components, self.component_flip_flops)]
            lines.append(f'    {name:24}{cells[0]:>10}{cells[1]:>12}')
        if self.members:
            lines.append(header('By kept member, unshared'))
        for m in self.members:
            lines.append(f'    {"%s: %s" % (m["position"], m["architecture"]):24}{show(m["luts"]):>10}{show(m.get("flip_flops")):>12}')
        return '\n'.join([*lines, *(['', *(f'Note: {n}' for n in self.notes)] if self.notes else [])])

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
