"""Vivado job folders and the way back. Vivado itself is not used: its commands are replaced by stand-ins that
return the archived LogicNet-S reports, so this checks our script and our reading, not any synthesis."""
import json
import re
import shutil
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from helpers import ROOT
from lutens.device import setup
from lutens.hardware import HardwareReport
from lutens.hardware.circuit import build_circuit
from lutens.hardware.export import export
from lutens.hardware.job import import_job, save_reports, write_job
from lutens.hardware.vivado import read_hierarchy, read_reports
from lutens.runs import open_run
from test_pipeline import Workspace, cli

ARCHIVE = ROOT / 'reference/logicnets/archived/jscs_synth_test'
SYNTH, PLACED, TIMING = (ARCHIVE / f'logicnet_0_{n}.rpt' for n in
                         ('utilization_synth', 'utilization_placed', 'timing_summary_routed'))

# Layout copied from a real `report_utilization -hierarchical` file. The numbers are invented.
HIERARCHY = '''\
| Tool Version : Vivado v.2020.2 (lin64)
| Command      : report_utilization -hierarchical -file utilization_hierarchy_routed.rpt
| Design       : ensemble
| Device       : xcvu9pflgb2104-2
| Design State : Routed

1. Utilization by Hierarchy
---------------------------

+--------------+------------+------------+------------+---------+------+-----+--------+--------+------+------------+
|   Instance   |   Module   | Total LUTs | Logic LUTs | LUTRAMs | SRLs | FFs | RAMB36 | RAMB18 | URAM | DSP Blocks |
+--------------+------------+------------+------------+---------+------+-----+--------+--------+------+------------+
| ensemble     |      (top) |        244 |        244 |       0 |    0 | 270 |      0 |      0 |    0 |          0 |
|   (ensemble) |      (top) |          3 |          3 |       0 |    0 |  62 |      0 |      0 |    0 |          0 |
|   add        |   combiner |         31 |         31 |       0 |    0 |  20 |      0 |      0 |    0 |          0 |
|   m0         |   member_0 | 120(0.01%) |        120 |       0 |    0 | 100 |      0 |      0 |    0 |          0 |
|     n0_1     | member_0_1 |          4 |          4 |       0 |    0 |   0 |      0 |      0 |    0 |          0 |
+--------------+------------+------------+------------+---------+------+-----+--------+--------+------+------------+
* Note: The sum of lower-level cells may be larger than their parent cells total, due to cross-hierarchy LUT combining
'''

# Every command is logged. `fails` makes the implementation of one clock target fail.
STANDINS = r'''
set log [open calls.txt a]
proc note {args} { puts $::log $args }
foreach c {create_project add_files set_property launch_runs wait_on_run open_run close_design close_project} {
    proc $c args "note $c {*}\$args"
}
proc get_runs {name} { return $name }
proc current_fileset {} { return sources_1 }
proc get_property {name run} {
    if {$name eq "PROGRESS"} { return 100% }
    if {$run eq "impl_1" && [string match "*@FAILS@*" $::out]} { return "route_design ERROR" }
    return "route_design Complete!"
}
proc give {name file} { file copy -force stand-ins/$name $file }
proc report_timing_summary {args} { give timing_$::clock.rpt [lindex $args end] }
proc report_utilization {args} {
    if {"-hierarchical_min_primitive_count" in $args} { error "unknown option" }
    if {"-hierarchical" in $args} { give hierarchy.rpt [lindex $args end]; return }
    give [file tail [lindex $args end]] [lindex $args end]
}
source job/run.tcl
'''


def stand_ins(folder, clocks, design='ensemble'):
    """The archived reports, relabelled as reports of our job."""
    folder.mkdir()
    text = lambda path: re.sub(r'(\| Design +: )logicnet_0', rf'\g<1>{design}', path.read_text())
    (folder / 'utilization_synth.rpt').write_text(text(SYNTH))
    (folder / 'utilization_routed.rpt').write_text(text(PLACED).replace('Fully Placed', 'Routed'))
    (folder / 'hierarchy.rpt').write_text(HIERARCHY)
    for c in clocks:
        (folder / f'timing_{c}.rpt').write_text(re.sub(r'(\{0\.000 0\.500\} +)1\.000 ', rf'\g<1>{c} ', text(TIMING)))


class Reading(unittest.TestCase):
    def edited(self, path, *changes):
        text = path.read_text()
        for old, new in changes:
            self.assertIn(old, text)
            text = text.replace(old, new)
        f = Path(self.dir, f'{len(list(Path(self.dir).iterdir()))}.rpt')
        f.write_text(text)
        return f

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = tmp.name

    def test_only_routed_results_count_as_final(self):
        with self.assertRaisesRegex(ValueError, 'Fully Placed'):   # placed, but nothing says it was routed
            read_reports(PLACED)
        with self.assertRaisesRegex(ValueError, 'after synthesis, but'):
            read_reports(SYNTH, TIMING)
        with self.assertRaisesRegex(ValueError, 'not written after routing'):
            read_reports(PLACED, self.edited(TIMING, ('_routed.rpt', '_synth.rpt')))
        r = read_reports(self.edited(PLACED, ('Fully Placed', 'Routed')))
        self.assertEqual((r.stage, r.luts, r.fmax_mhz), ('placed_and_routed', 244, None))

    def test_failed_timing_checks_are_not_hidden(self):
        row = '0.298        0.000                      0                  238        0.056 '
        r = read_reports(PLACED, self.edited(TIMING, (row, row.replace('0.056', '-0.01'))), 5)
        self.assertEqual((r.fmax_mhz, r.latency_ns, r.luts), (None, None, 244))
        self.assertIn('Hold check failed', ' '.join(r.notes))
        slow = read_reports(PLACED, self.edited(TIMING, ('0.225        0.000 ', '0.100        0.000 ')))
        self.assertIn('about 1250 MHz', ' '.join(slow.notes))
        self.assertNotIn('pulse', ' '.join(read_reports(PLACED, TIMING).notes))
        late = read_reports(PLACED, self.edited(TIMING, ('      0.298 ', '     -0.250 ')))
        self.assertAlmostEqual(late.fmax_mhz, 800)

    def test_hierarchy(self):
        got = read_hierarchy(self.edited_text(HIERARCHY))
        self.assertEqual(got, {'(top)': (3, 62), 'add': (31, 20), 'm0': (120, 100)})
        with self.assertRaises(ValueError):
            read_hierarchy(PLACED)

    def edited_text(self, text):
        f = Path(self.dir, 'h.rpt')
        f.write_text(text)
        return f


class Archived(unittest.TestCase):
    def test_same_logic_as_the_archived_circuit(self):
        """Vivado kept 193, 16, 20 and 6 LUTs with 6, 5, 4 and 3 inputs: exactly our functions with that many inputs."""
        setup('cpu')
        run = open_run(ARCHIVE)
        needed, ours = None, Counter()
        for l in reversed(build_circuit(run.model()).members[0].layers):
            below, at = set(), np.arange(2 ** l.address_bits)
            for r in range(len(l.neurons)):
                for o in range(l.out_bits):
                    if needed is None or (r, o) in needed:
                        f = l.tables[r] >> o & 1
                        used = [b for b in range(l.address_bits) if (f != f[at ^ 1 << b]).any()]
                        ours[len(used)] += 1
                        below |= {(int(l.inputs[r][l.inputs.shape[1] - 1 - b // l.in_bits]), b % l.in_bits) for b in used}
            needed = below
        vivado = {int(n): int(k) for n, k in re.findall(r'^\| LUT(\d) +\| +(\d+)', SYNTH.read_text(), re.M)}
        self.assertEqual({n: ours[n] for n in (6, 5, 4, 3)}, {n: vivado[n] for n in (6, 5, 4, 3)})
        # Vivado merged three functions of one or two inputs.
        self.assertEqual((ours[2] + ours[1], vivado[2] + vivado[1]), (13, 10))

    def test_other_pickles_are_refused(self):
        with tempfile.TemporaryDirectory() as d:
            Path(d, 'best_accuracy.pth').write_bytes(b'anything')
            with self.assertRaisesRegex(ValueError, 'not one of the archived'):
                open_run(d)
        with self.assertRaisesRegex(ValueError, 'without the rows'):
            open_run(ARCHIVE).verify()


@unittest.skipUnless(shutil.which('tclsh'), 'needs tclsh')
class Jobs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        setup('cpu')
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.circuit = Path(cls.tmp.name, 'circuit')
        export(ARCHIVE, cls.circuit)

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(dir=self.tmp.name))
        self.job = self.dir / 'job'

    def vivado(self, fails='never', clocks=('1.000', '2.000')):
        if not (self.dir / 'stand-ins').exists():
            stand_ins(self.dir / 'stand-ins', clocks)
        (self.dir / 'harness.tcl').write_text(STANDINS.replace('@FAILS@', fails))
        p = subprocess.run(['tclsh', 'harness.tcl'], cwd=self.dir, capture_output=True, text=True, timeout=60)
        return p.returncode, p.stdout + p.stderr

    def test_round_trip(self):
        write_job(self.circuit, self.job, [1, 2])
        self.assertEqual(import_job(self.job), ({}, ['1.000', '2.000']))   # nothing is claimed before Vivado ran
        code, out = self.vivado()
        self.assertEqual(code, 0, out)
        calls = (self.dir / 'calls.txt').read_text()
        for needed in ('-mode out_of_context', 'ARGS.RETIMING true', 'Flow_PerfOptimized_high', 'set_property top ensemble',
                       'launch_runs impl_1 -to_step route_design', '-part xcvu9p-flgb2104-2-i', 'clock_2.000ns.xdc'):
            self.assertIn(needed, calls)
        reports, missing = import_job(self.job)
        self.assertEqual((sorted(reports), missing), (
            [(s, c) for s in ('placed_and_routed', 'synthesized') for c in ('1.000', '2.000')], []))
        r = reports['placed_and_routed', '1.000']
        self.assertEqual((r.luts, r.flip_flops, r.scope, r.latency_cycles, r.functionally_verified),
                         (244, 270, 'circuit', 5, False))
        self.assertAlmostEqual(r.throughput_per_s, 1e9 / .702)
        self.assertEqual(r.circuit['kept_members'], [0])
        self.assertTrue(r.circuit['archived'])
        self.assertEqual(r.members, [dict(position=0, architecture='logicnets', luts=120, flip_flops=100)])
        self.assertNotIn('combiner', r.components)   # a single network has none
        s = reports['synthesized', '2.000']
        self.assertEqual((s.luts, s.fmax_mhz, s.latency_ns, s.clock_period_ns), (245, None, None, 2))

        files = save_reports(reports, self.dir / 'hardware')
        self.assertEqual(len(files), 4)
        self.assertTrue(all(f.name.startswith('892310cee021-') for f in files))
        self.assertEqual(HardwareReport.load(files[1]), list(reports.values())[1])
        save_reports(reports, self.dir / 'hardware')   # the same again changes nothing
        r.luts = 1
        with self.assertRaisesRegex(FileExistsError, 'another result'):
            save_reports(reports, self.dir / 'hardware')

    def test_a_failed_target_is_reported_and_retried(self):
        write_job(self.circuit, self.job, [1, 2])
        code, out = self.vivado(fails='1.000')
        self.assertEqual(code, 1)
        self.assertIn('FAILED at 1.000 ns: implementation: route_design ERROR', out)
        reports, missing = import_job(self.job)
        self.assertEqual((sorted({c for _, c in reports}), missing), (['2.000'], ['1.000']))
        (self.dir / 'calls.txt').unlink()
        self.assertEqual(self.vivado()[0], 0)
        self.assertNotIn('clock_2.000ns', (self.dir / 'calls.txt').read_text())   # finished work is kept
        self.assertEqual(import_job(self.job)[1], [])

    def test_foreign_results_are_refused(self):
        write_job(self.circuit, self.job, [1])
        self.vivado()
        results = self.job / 'results/clock_1.000ns'
        def refused(path, old, new, reason):
            before = path.read_text()
            self.assertIn(old, before)
            path.write_text(before.replace(old, new))
            with self.assertRaisesRegex(ValueError, reason):
                import_job(self.job)
            path.write_text(before)

        refused(self.job / 'circuit.v', '// ', '//  ', 'changed after the job')
        refused(self.job / 'run.tcl', 'RETIMING true', 'RETIMING false', 'changed after the job')
        refused(results / 'utilization_routed.rpt', ': ensemble', ': logicnet_0', "describes design 'logicnet_0'")
        refused(results / 'utilization_synth.rpt', 'xcvu9pflgb2104-2', 'xcku3pffva676-1', 'another FPGA')
        refused(results / 'timing_summary_routed.rpt', '1.000           1000', '2.000           1000', 'for a 2.0 ns clock')
        refused(results / 'utilization_routed.rpt', ': Routed', ': Synthesized', 'after synthesis, but')
        refused(results / 'utilization_synth.rpt', ': Synthesized', ': Routed', 'one report after synthesis')
        (results / 'finished.txt').write_text('0' * 64)
        with self.assertRaisesRegex(ValueError, 'another job'):
            import_job(self.job)

    def test_refused_jobs(self):
        circuit = self.dir / 'circuit'
        shutil.copytree(self.circuit, circuit)
        for wrong in (dict(clocks=[]), dict(clocks=[1, 1.0001]), dict(clocks=[0]), dict(clocks=[1], part='a; exit'),
                      dict(clocks=[1], strategy='a} b')):
            with self.assertRaises(ValueError):
                write_job(circuit, self.job, **wrong)
        (circuit / 'circuit.v').write_text('module ensemble; endmodule')
        with self.assertRaisesRegex(ValueError, 'changed after the export'):
            write_job(circuit, self.job, [1])
        self.assertFalse(self.job.exists())
        export(ARCHIVE, self.dir / 'winner', winner=True)
        with self.assertRaisesRegex(ValueError, 'without --winner'):
            write_job(self.dir / 'winner', self.job, [1])


@unittest.skipUnless(shutil.which('tclsh') and shutil.which('verilator'), 'needs tclsh and Verilator')
class JobCommands(Workspace):
    def test_a_pruned_ensemble_by_command_line(self):
        run = self.train('xs-neuralut', 'run')
        cli('export', run, '--keep-members', 0, 2, '--out', self.dir / 'circuit')
        self.assertIn('NOT verified', cli('vivado', self.dir / 'circuit', '--out', self.dir / 'early'))
        cli('simulate', self.dir / 'circuit')
        self.assertIn('Nothing was synthesized', cli('vivado', self.dir / 'circuit', '--out', self.dir / 'job'))
        stand_ins(self.dir / 'stand-ins', ['1.000'])
        (self.dir / 'harness.tcl').write_text(STANDINS.replace('@FAILS@', 'never'))
        subprocess.run(['tclsh', 'harness.tcl'], cwd=self.dir, check=True, capture_output=True, timeout=60)
        self.assertIn('2 records', cli('import', self.dir / 'job', '--out', self.dir / 'hardware'))
        files = [HardwareReport.load(p) for p in sorted((self.dir / 'hardware').iterdir())]
        r = next(f for f in files if f.stage == 'placed_and_routed')
        self.assertTrue(r.functionally_verified and r.circuit['smoke'])
        self.assertEqual((r.circuit['kept_members'], r.circuit['trained_members']), ([0, 2], 4))
        self.assertEqual((r.components['combiner'], r.component_flip_flops['combiner']), (31, 20))
        # A member that Vivado dissolved stays unknown.
        self.assertEqual([(m['position'], m['luts']) for m in r.members], [(0, 120), (2, None)])
        self.assertIn('COMPLETE CIRCUIT', r.text())


if __name__ == '__main__':
    unittest.main()
