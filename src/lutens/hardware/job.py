"""`lutens vivado` and `lutens import`: a folder for a machine with Vivado, and the way back.

Vivado is not needed here. `write_job` makes a folder that needs nothing else from this repository:

  circuit.v                    the design, unchanged from `lutens export`
  clock_1.000ns.xdc            one clock constraint per target
  run.tcl                      synthesis, placement and routing for every target
  job.json                     what the circuit is, the settings, and the hash of every file above
  results/clock_1.000ns/       written by run.tcl: four Vivado reports and finished.txt

`import_job` reads the results into HardwareReports. It refuses reports that do not belong to the job.
"""
import hashlib
import json
import re
import shutil
from pathlib import Path

from ..device import provenance
from ..train import dump, file_hash
from . import HardwareReport
from .vivado import _header, read_hierarchy, read_reports

PART = 'xcvu9p-flgb2104-2-i'            # AmigoLUT
STRATEGY = 'Flow_PerfOptimized_high'    # AmigoLUT, for synthesis. Implementation uses Vivado's defaults.
REPORTS = dict(synthesis='utilization_synth.rpt', routed='utilization_routed.rpt',
               hierarchy='utilization_hierarchy_routed.rpt', timing='timing_summary_routed.rpt')

# Same steps as vivadocompile.tcl of github.com/maltanar/oh-my-xilinx, which logicnets/synthesis.py calls:
# project mode, out of context, retiming on. Unlike it, this script stops when a step fails.
SCRIPT = r'''# Written by lutens vivado. Run it inside this folder on a machine with Vivado:
#   vivado -mode batch -source run.tcl
# Finished clock targets are skipped, so an interrupted job can simply be started again.
set here [file dirname [file normalize [info script]]]
set failed {}
foreach clock {@CLOCKS@} {
    set out $here/results/clock_${clock}ns
    if {[file exists $out/finished.txt]} { continue }
    file delete -force $out
    file mkdir $out
    if {[catch {
        create_project -force job $here/build/clock_${clock}ns -part @PART@
        add_files -norecurse $here/circuit.v
        add_files -fileset constrs_1 -norecurse $here/clock_${clock}ns.xdc
        set_property top ensemble [current_fileset]
        set synth [get_runs synth_1]
        set impl [get_runs impl_1]
        set_property strategy {@STRATEGY@} $synth
        set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value {-mode out_of_context} -objects $synth
        set_property STEPS.SYNTH_DESIGN.ARGS.RETIMING true $synth
        set_property strategy {Vivado Implementation Defaults} $impl

        launch_runs synth_1
        wait_on_run synth_1
        if {[get_property PROGRESS $synth] ne {100%}} { error "synthesis: [get_property STATUS $synth]" }
        open_run synth_1
        report_utilization -file $out/utilization_synth.rpt
        close_design

        launch_runs impl_1 -to_step route_design
        wait_on_run impl_1
        if {![string match {route_design Complete*} [get_property STATUS $impl]]} {
            error "implementation: [get_property STATUS $impl]"
        }
        open_run impl_1
        report_utilization -file $out/utilization_routed.rpt
        report_timing_summary -max_paths 10 -file $out/timing_summary_routed.rpt
        # Newer versions leave out small instances unless told otherwise. Older ones lack the option.
        if {[catch {report_utilization -hierarchical -hierarchical_min_primitive_count 0 \
                    -file $out/utilization_hierarchy_routed.rpt}]} {
            report_utilization -hierarchical -file $out/utilization_hierarchy_routed.rpt
        }
        close_project
        set mark [open $out/finished.txt w]
        puts $mark {@ID@}
        close $mark
    } message]} {
        puts "FAILED at $clock ns: $message"
        lappend failed $clock
        catch {close_project}
    }
}
if {[llength $failed]} {
    puts "Not finished: $failed ns. Run this script again to retry."
    exit 1
}
puts "Finished. Copy this folder back and run: lutens import FOLDER"
'''


def clock_name(ns):
    return f'{ns:.3f}'


def write_job(circuit_dir, out, clocks, part=PART, strategy=STRATEGY):
    """Prepare `out` from a directory written by `lutens export`, which is only read."""
    source, out = Path(circuit_dir), Path(out)
    c, estimate = (json.loads((source / name).read_text()) for name in ('circuit.json', 'cost.json'))
    if file_hash(source / 'circuit.v') != c['circuit_sha256']:
        raise ValueError(f'{source}/circuit.v changed after the export')
    if c['output']['winner_port']:
        raise ValueError('This circuit also chooses the winning class. Reports for it would not compare with other '
                         'circuits, so export it without --winner')
    if not re.fullmatch(r'[\w-]+', part) or not re.fullmatch(r'[\w ]+', strategy):
        raise ValueError(f'Unusual characters in {part!r} or {strategy!r}')
    names = [clock_name(ns) for ns in clocks]
    if not names or len(set(names)) != len(names) or min(clocks) < .001:
        raise ValueError('Give different positive clock targets in ns, with at most three decimals')
    checked = source / 'verification.json'
    checked = json.loads(checked.read_text()) if checked.exists() else {}
    verified = checked.get('functionally_verified') is True and checked['circuit_sha256'] == c['circuit_sha256']

    settings = dict(part=part, synthesis_strategy=strategy, implementation_strategy='Vivado Implementation Defaults',
                    out_of_context=True, retiming=True, clock_targets_ns=[float(n) for n in names])
    job_id = hashlib.sha256(json.dumps([c['circuit_sha256'], c['run']['sha256'], settings]).encode()).hexdigest()
    script = SCRIPT
    for key, value in dict(CLOCKS=' '.join(names), PART=part, STRATEGY=strategy, ID=job_id).items():
        script = script.replace(f'@{key}@', value)
    out.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(source / 'circuit.v', out / 'circuit.v')
    (out / 'run.tcl').write_text(script)
    for n in names:
        (out / f'clock_{n}ns.xdc').write_text(f'create_clock -name clk -period {n} [get_ports clk]\n')
    job = dict(kind='lutens-vivado-job', id=job_id, top='ensemble', settings=settings,
               circuit=dict(checkpoint_sha256=c['run']['sha256'], label=c['run']['label'],
                            archived=c['run'].get('archived', False), smoke=c['smoke'], combiner=c['combiner'],
                            trained_members=c['trained_members'], kept_members=c['kept_members'],
                            architectures=[m['architecture'] for m in c['members']],
                            circuit_sha256=c['circuit_sha256']),
               latency_cycles=c['latency_cycles'], inputs_per_cycle=c['inputs_per_cycle'],
               functionally_verified=verified, estimate=estimate,
               files={p.name: file_hash(p) for p in sorted(out.iterdir())}, **provenance('cpu'))
    dump(out / 'job.json', job)
    return job


def _belongs(job, clock, folder):
    """Refuse reports of another design, FPGA part or clock."""
    if (folder / 'finished.txt').read_text().strip() != job['id']:
        raise ValueError(f'{folder} holds results of another job')
    plain = lambda s: (s or '').replace('-', '')
    for name in REPORTS.values():
        text = (folder / name).read_text()
        if _header(text, 'Design') != job['top']:
            raise ValueError(f'{folder / name} describes design {_header(text, "Design")!r}, not {job["top"]!r}')
        # Vivado writes the part in several shortened forms, such as xcvu9pflgb2104-2.
        device = plain(_header(text, 'Device'))
        if not device or not plain(job['settings']['part']).startswith(device):
            raise ValueError(f'{folder / name} is for another FPGA than {job["settings"]["part"]}')


def _parts(report, job, hierarchy):
    """Measured parts, listed apart from the circuit. A part that Vivado dissolved stays unknown."""
    rows = read_hierarchy(hierarchy)
    c = job['circuit']
    names = {'outside members and combiner': '(top)'}
    if job['estimate']['component_flip_flops']['combiner']:
        names['combiner'] = 'add'
    unknown = (None, None)
    report.components = {k: rows.get(v, unknown)[0] for k, v in names.items()}
    report.component_flip_flops = {k: rows.get(v, unknown)[1] for k, v in names.items()}
    report.members = [dict(position=p, architecture=a, luts=rows.get(f'm{p}', unknown)[0],
                           flip_flops=rows.get(f'm{p}', unknown)[1])
                      for p, a in zip(c['kept_members'], c['architectures'])]
    report.notes.append('Parts follow the module borders that Vivado kept. Retiming and shared LUTs move logic across '
                        'them, so they need not add up to the circuit.')


def import_job(folder):
    """({(stage, clock): HardwareReport}, clock targets without results). Nothing is written."""
    folder = Path(folder)
    job = json.loads((folder / 'job.json').read_text())
    if job.get('kind') != 'lutens-vivado-job':
        raise ValueError(f'{folder} is not a job folder written by lutens vivado')
    for name, sha in job['files'].items():
        if file_hash(folder / name) != sha:
            raise ValueError(f'{folder / name} changed after the job was written, so its results are for something else')
    found, missing = {}, []
    for target in job['settings']['clock_targets_ns']:
        clock = clock_name(target)
        results = folder / 'results' / f'clock_{clock}ns'
        if not (results / 'finished.txt').exists():
            missing.append(clock)
            continue
        _belongs(job, clock, results)
        path = {k: results / name for k, name in REPORTS.items()}
        synthesized = read_reports(path['synthesis'], latency_cycles=job['latency_cycles'])
        routed = read_reports(path['routed'], path['timing'], job['latency_cycles'])
        if (synthesized.stage, routed.stage) != ('synthesized', 'placed_and_routed'):
            raise ValueError(f'{results}: expected one report after synthesis and one after routing')
        if clock_name(routed.clock_period_ns) != clock:
            raise ValueError(f'{path["timing"]} is for a {routed.clock_period_ns} ns clock, not {clock} ns')
        synthesized.clock_period_ns = routed.clock_period_ns
        if routed.fmax_mhz:
            routed.throughput_per_s = routed.fmax_mhz * 1e6 * job['inputs_per_cycle']
        _parts(routed, job, path['hierarchy'])
        routed.files[path['hierarchy'].name] = file_hash(path['hierarchy'])
        for r in (synthesized, routed):
            r.circuit = job['circuit']
            r.functionally_verified = job['functionally_verified']
            r.includes, r.excludes = job['estimate']['includes'], job['estimate']['excludes']
            r.notes += ['Out of context: no input or output pins, and no limit of the clock network.',
                        *(['The RTL was compared with the network in simulation. The netlist from Vivado was not.']
                          if r.functionally_verified else [])]
            found[r.stage, clock] = r
    return found, missing


def save_reports(reports, out):
    """One file per result, named after checkpoint, circuit, stage and clock. An existing result is never replaced."""
    out, written = Path(out), []
    for (stage, clock), r in reports.items():
        c = r.circuit
        path = out / f'{c["checkpoint_sha256"][:12]}-{c["circuit_sha256"][:8]}-{stage}-{clock}ns.json'
        if path.exists() and HardwareReport.load(path) != r:
            raise FileExistsError(f'{path} already holds another result for this circuit and clock')
        written.append((path, r))
    out.mkdir(parents=True, exist_ok=True)
    for path, r in written:
        r.save(path)
    return [path for path, _ in written]


def comparison(job, reports):
    """Rows (what, LUTs, flip-flops, Fmax) with the estimate first."""
    rows = [('estimated by lutens', job['estimate']['luts'], job['estimate']['flip_flops'], None)]
    rows += [(f'{stage.replace("_", " ")}, {clock} ns target', r.luts, r.flip_flops, r.fmax_mhz)
             for (stage, clock), r in reports.items()]
    show = lambda v: 'unknown' if v is None else f'{v:,.0f}'
    return '\n'.join(f'  {name:38}{show(l):>10} LUTs{show(f):>10} flip-flops{show(m):>10} MHz' for name, l, f, m in rows)
