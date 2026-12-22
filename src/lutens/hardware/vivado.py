"""Read Vivado utilization and timing reports into a HardwareReport.

Replaces the parsing in logicnets/synthesis.py, which turned unreadable values into 0 and
reported Fmax 0 whenever the slack was exactly 0. This only reads reports. Running Vivado and
generating RTL are a separate milestone, see docs/HARDWARE.md.
"""
import hashlib
import re
from pathlib import Path

from . import HardwareReport

ROWS = dict(luts=('CLB LUTs', 'Slice LUTs'), flip_flops=('CLB Registers', 'Slice Registers'),
            dsps=('DSPs',), brams=('Block RAM Tile',))


def _header(text, name):
    m = re.search(rf'^\|\s*{name}\s*:\s*(.+?)\s*$', text, re.M)
    return m and m.group(1)


def _used(text, labels):
    for label in labels:
        m = re.search(rf'^\|\s*{re.escape(label)}\*?\s*\|\s*([\d.]+)\s*\|', text, re.M)
        if m:
            return float(m.group(1))
    return None


def read_reports(utilization, timing=None, latency_cycles=None, scope='circuit'):
    """`latency_cycles` must come from the RTL design. Reports do not contain it."""
    paths = [Path(p) for p in (utilization, timing) if p]
    text = paths[0].read_text()
    state = _header(text, 'Design State') or ''
    values = {k: _used(text, labels) for k, labels in ROWS.items()}
    if values['luts'] is None:
        raise ValueError(f'{utilization} is not a Vivado utilization report')
    stage, period, fmax, notes = 'synthesized', None, None, []
    if timing:
        t = paths[1].read_text()
        clocks = re.findall(r'^\w+\s+\{[\d. ]+\}\s+([\d.]+)\s+[\d.]+\s*$', t, re.M)
        slack = re.search(r'Design Timing Summary.*?\n\s*-{3}[- ]*\n\s*(-?[\d.]+)\s', t, re.S)
        if len(clocks) != 1 or not slack:
            raise ValueError(f'{timing}: expected one clock and a timing summary')
        period, wns = float(clocks[0]), float(slack.group(1))
        fmax = 1000 / (period - wns)
        # Vivado's own flow names the post-route timing report *_routed.rpt in the logged command.
        if '_routed.rpt' in (_header(t, 'Command') or '') and 'Placed' in state:
            stage = 'placed_and_routed'
        notes.append(f'Fmax from one run at a {period} ns target with {wns} ns slack, not a frequency search.')
    ns = latency_cycles * 1000 / fmax if latency_cycles and fmax else None
    return HardwareReport(
        stage=stage, scope=scope, source=_header(text, 'Tool Version') or 'Vivado, unknown version', **values,
        latency_cycles=latency_cycles, latency_ns=ns, fmax_mhz=fmax, part=_header(text, 'Device'),
        clock_period_ns=period, notes=notes,
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
