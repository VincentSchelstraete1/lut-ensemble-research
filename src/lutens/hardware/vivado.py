"""Read Vivado utilization and timing reports into a HardwareReport.

Replaces the parsing in logicnets/synthesis.py, which turned unreadable values into 0 and
reported Fmax 0 whenever the slack was exactly 0. This only reads reports. job.py prepares the Vivado
runs that write them, see docs/HARDWARE.md.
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


def read_hierarchy(path):
    """{instance: (LUTs, flip-flops)} one level below the top, from `report_utilization -hierarchical`.

    '(top)' holds the logic outside all instances. Vivado adds that instances may add up to more than
    their parent, because LUTs can be shared across them.
    """
    columns, top, found = None, None, {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith('|'):
            continue
        cells = line.split('|')[1:-1]
        names = [c.strip() for c in cells]
        if names[:2] == ['Instance', 'Module']:
            columns = names
        elif columns and len(names) == len(columns):
            depth, row = len(cells[0]) - len(cells[0].lstrip()), dict(zip(columns, names))
            count = lambda name: float(m.group()) if (m := re.match(r'\d+', row.get(name, ''))) else None
            if top is None:
                top = depth, names[0]
            elif depth == top[0] + 2:   # every level is indented by two spaces
                own = names[0] == f'({top[1]})'
                found['(top)' if own else names[0]] = count('Total LUTs'), count('FFs')
    if top is None:
        raise ValueError(f'{path} is not a hierarchical Vivado utilization report')
    return found


def read_reports(utilization, timing=None, latency_cycles=None, scope='circuit'):
    """`latency_cycles` must come from the RTL design. Reports do not contain it."""
    paths = [Path(p) for p in (utilization, timing) if p]
    text = paths[0].read_text()
    state = _header(text, 'Design State') or ''
    values = {k: _used(text, labels) for k, labels in ROWS.items()}
    if values['luts'] is None:
        raise ValueError(f'{utilization} is not a Vivado utilization report')
    # A placed design is not final and not a synthesis result, so without a routed timing report it has no stage.
    stage = {'Synthesized': 'synthesized', 'Routed': 'placed_and_routed', 'Fully Routed': 'placed_and_routed'}.get(state)
    period, fmax, notes = None, None, []
    if timing:
        t = paths[1].read_text()
        clocks = re.findall(r'^\w+\s+\{[\d. ]+\}\s+([\d.]+)\s+[\d.]+\s*$', t, re.M)
        summary = re.search(r'Design Timing Summary.*?\n\s*-{3}[- ]*\n([-\d. ]+)\n', t, re.S)
        numbers = [float(v) for v in summary.group(1).split()] if summary else []
        if len(clocks) != 1 or len(numbers) != 12:
            raise ValueError(f'{timing}: expected one clock and a timing summary')
        if '_routed.rpt' not in (_header(t, 'Command') or ''):
            raise ValueError(f'{timing} was not written after routing, so it says nothing final about speed')
        # Worst slack of the setup, hold and pulse-width checks.
        period, wns, whs, wpws = float(clocks[0]), numbers[0], numbers[4], numbers[8]
        fmax = 1000 / (period - wns)
        # Vivado's own flow names the post-route timing report *_routed.rpt in the logged command.
        if 'Placed' in state:
            stage = 'placed_and_routed'
        notes.append(f'Fmax from one run at a {period} ns target with {wns} ns slack, not a frequency search.')
        if period - 2 * wpws > period - wns:
            notes.append(f'The shortest allowed clock pulse limits the clock to about {1000 / (period - 2 * wpws):.0f} MHz, '
                         'below this Fmax.')
        if whs < 0:   # a slower clock does not repair a hold violation
            fmax = None
            notes.append(f'Hold check failed by {-whs} ns, so this circuit has no valid clock speed.')
        if stage == 'synthesized':
            raise ValueError(f'{utilization} was written after synthesis, but {timing} after routing')
    if stage is None:
        raise ValueError(f'{utilization}: design state {state!r} is neither synthesized nor known to be routed')
    ns = latency_cycles * 1000 / fmax if latency_cycles and fmax else None
    return HardwareReport(
        stage=stage, scope=scope, source=_header(text, 'Tool Version') or 'Vivado, unknown version', **values,
        latency_cycles=latency_cycles, latency_ns=ns, fmax_mhz=fmax, part=_header(text, 'Device'),
        clock_period_ns=period, notes=notes,
        files={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
