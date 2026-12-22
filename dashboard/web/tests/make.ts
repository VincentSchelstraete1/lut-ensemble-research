import type { Analysis, ExperimentPlan, Hardware, Index, PlannedRun, PruningExperiment, Run } from '../src/lib/types'

/** Invented values, used by tests only. They never reach the server or the built page. */
export function run(over: Partial<Run> = {}): Run {
  return {
    id: 'a~b~x-1', source: 'a', folder: 'x-1', path: 'runs/b/x-1', legacy: false, status: 'complete', smoke: false, problems: [],
    model: 'NeuraLUT-XS', architectures: ['neuralut'], layout: 'hybrid', members: 4, seed: 1101, spec: { shared_output_bitwidth: 3 }, training: {},
    dataset: 'jsc', dataset_hash: 'd', protocol: 'p1', rows: {}, epochs_planned: 100, epochs_done: 100,
    best: { epoch: 90, accuracy: 70, loss: 0.9, rows: 10, final: true }, cycles: [], seconds: 600, seconds_per_epoch: 6, eta_seconds: null,
    parameters: 1000, checkpoints: [], checkpoint_sha256: null, cohort: 'c1', variant: 'v1', provenance: {}, updated_at: 1000, ...over,
  } as unknown as Run
}
export function hardware(over: Partial<Hardware> = {}): Hardware {
  return {
    id: 'h', label: 'h', origin: 'experiment', run: null, architecture: 'neuralut', stage: 'estimated', smoke: false, accuracy: 70, accuracy_role: 'validation',
    luts: 100, flip_flops: null, dsps: null, brams: null, latency_cycles: null, latency_ns: null, fmax_mhz: null, throughput_per_s: null, components: {}, component_flip_flops: {}, member_costs: [],
    scope: 'circuit', architectures: ['neuralut'], chosen_by: [], circuit_key: null, verified: false, notes: [], excludes: [], part: null, clock_period_ns: null, ...over,
  } as unknown as Hardware
}
export const index = (over: Partial<Index> = {}): Index => ({
  sources: [{ name: 'a', path: '/a' }], runs: [], pruning: [] as PruningExperiment[], hardware: [], plans: [], problems: [], archive: [], baselines: [], budget: null, milestones: [],
  analyses: [], planner: [], planner_note: null, seeds: { pruning: { summaries: [], comparisons: [] }, sizes: {} }, ...over,
} as unknown as Index)

export function analysis(over: Partial<Analysis> = {}): Analysis {
  const classes = ['g', 'q'], confusion = [[60, 40], [20, 80]], member = { accuracy: 55, loss: 1, tied_rows: 5, recall: [60, 80], confusion, accuracy_without: 56, loss_without: 0.95 }
  return {
    id: 'a~analysis~x', source: 'a', folder: 'x', path: '/a/x', smoke: false, rows: 100, protocol: 'p1', classes, labels: ['NeuraLUT-XS-n2-s1101'], checkpoints: ['c'],
    pool: [0, 1].map(i => ({ architecture: i ? 'polylut' : 'neuralut', model: 'M', index: i, seed: 1101, luts: 80 })), members: [member, { ...member, accuracy: 50 }],
    pairs: { agreement: [[100, 42], [42, 100]], error_correlation: [[1, null], [null, null]], rescue: [[0, 11], [16, 0]] },
    ensemble: { accuracy: 70.25, loss: 0.9, recall: [60, 80], confusion, mean_member: 52.5, best_member: 55, any_member: 82, missed: 12, mean_agreement: 42, mean_error_correlation: null },
    estimated_circuit_luts: null, updated_at: 1000, provenance: {}, ...over,
  }
}
export const planned = (over: Partial<PlannedRun> = {}): PlannedRun => ({
  name: 'neuralut-xs-n1-s1', model: 'NeuraLUT-XS', architecture: 'neuralut', members: 1, seed: 1, run: null, status: 'planned', elsewhere: null, epochs_done: 0, resumed: 0, dirty: null, commit: null,
  steps: null, command: 'lutens train --config a.yml --out runs/x', next: null, ...over,
})
export const plan = (items: PlannedRun[], over: Partial<ExperimentPlan> = {}): ExperimentPlan => ({
  id: 'sizes', file: 'plans/sizes.yml', out: 'runs/sizes', epochs: 100, smoke: false, layout: 'hybrid', aggregation: 'sum', question: null, hypothesis: null, decision: null, items, ...over,
})
export function pruned(over: Partial<PruningExperiment> = {}): PruningExperiment {
  const scores = (accuracy: number) => ({ accuracy, accuracy_argmax: accuracy, loss: 1, macro_auc: null })
  const result = (selector: string, members: number[], accuracy: number, luts: number | null, seed: number | null = null) => ({ selector, seed, keep: members.length, members, select: scores(accuracy + 1), explore: scores(accuracy), luts })
  return {
    id: 'a~e', source: 'a', folder: 'e', path: '/a/e', smoke: false, withheld: false, explored: true, problems: [], updated_at: 1000, provenance: {}, protocol: 'p1', combiner: 'sum', select_role: 'select', explore_rows: 100,
    checkpoints: ['c'], labels: ['NeuraLUT-XS-n2-s1101'], pool: analysis().pool, runs: [], contribution: [{ member: 0, solo: 55, loss_without: 0.1 }, { member: 1, solo: 50, loss_without: null }], seed_group: 'G',
    results: [result('unpruned', [0, 1], 80, 200), result('greedy', [0], 72, 50), result('random', [1], 60, null, 0), result('random', [0], 72, null, 1)], ...over,
  }
}
