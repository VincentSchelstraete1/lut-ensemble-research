import type { Hardware, Index, PruningExperiment, Run } from '../src/lib/types'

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
    luts: 100, flip_flops: null, dsps: null, brams: null, latency_ns: null, fmax_mhz: null, throughput_per_s: null, components: {}, ...over,
  } as unknown as Hardware
}
export const index = (over: Partial<Index> = {}): Index => ({
  sources: [{ name: 'a', path: '/a' }], runs: [], pruning: [] as PruningExperiment[], hardware: [], plans: [], problems: [], archive: [], baselines: [], budget: null, milestones: [], ...over,
} as unknown as Index)
