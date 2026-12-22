/**
 * The one place to describe things the dashboard can show.
 * Add an architecture, metric, selector, combiner or hardware measure here and every page picks it up.
 */
import type { Hardware, Num, Run, Stage } from './types'
import { count, decimal, duration, percent } from './format'

/* ---- Architectures: colour and marker belong to the architecture and never change with filters. ---- */

export interface Architecture {
  label: string
  color: string
  /** Light to dark, for ensemble sizes 1, 2-4, 5-8, more. */
  ramp: [string, string, string, string]
  tint: string
  symbol: string
}

export const ARCHITECTURES: Record<string, Architecture> = {
  neuralut: { label: 'NeuraLUT', color: '#7B61D9', ramp: ['#B3A2EE', '#9680E2', '#7459CF', '#4E37A0'], tint: 'lavender', symbol: 'circle' },
  logicnets: { label: 'LogicNets', color: '#2FA57E', ramp: ['#6FBE9D', '#46AC86', '#23845F', '#115540'], tint: 'sage', symbol: 'rect' },
  polylut: { label: 'PolyLUT', color: '#E0692B', ramp: ['#F0A67A', '#E27F47', '#BF5820', '#853A10'], tint: 'peach', symbol: 'triangle' },
}
const OTHER: Omit<Architecture, 'label'> = { color: '#3E80D2', ramp: ['#93B8EA', '#6496DD', '#3B72C0', '#224C8C'], tint: 'sky', symbol: 'diamond' }

export function architecture(key: string | null | undefined): Architecture {
  return ARCHITECTURES[key ?? ''] ?? { ...OTHER, label: key || 'Mixed' }
}
export const architectureOf = (r: { architectures: string[] }) =>
  architecture(r.architectures.length === 1 ? r.architectures[0] : 'Mixed')
export const sizeColor = (a: Architecture, members: number) => a.ramp[members <= 1 ? 0 : members <= 4 ? 1 : members <= 8 ? 2 : 3]

/* ---- Run metrics ---- */

export interface Metric<T> {
  key: string
  label: string
  axis: string
  better: 'high' | 'low'
  /** Amounts start their axis at zero. Scores do not. */
  zero?: boolean
  get: (item: T) => Num
  format: (v: Num) => string
}

export const RUN_METRICS: Metric<Run>[] = [
  { key: 'accuracy', label: 'Validation accuracy', axis: 'Validation accuracy (%)', better: 'high', get: r => r.best?.accuracy ?? null, format: percent },
  { key: 'loss', label: 'Validation loss', axis: 'Validation loss', better: 'low', get: r => r.best?.loss ?? null, format: v => decimal(v, 4) },
  { key: 'time', label: 'Training time', axis: 'Training time (minutes)', better: 'low', zero: true, get: r => (r.seconds === null ? null : r.seconds / 60), format: v => (v === null ? '–' : duration(v * 60)) },
  { key: 'parameters', label: 'Trainable parameters', axis: 'Trainable parameters', better: 'low', zero: true, get: r => r.parameters, format: count },
]

/* ---- Pruning strategies. A selector missing here still appears, under its own name. ---- */

/** The marker and dash repeat what the colour says, for readers who cannot tell the colours apart. */
export interface Selector { label: string; color: string; note: string; symbol: string; dashed?: boolean }
export const SELECTORS: Record<string, Selector> = {
  greedy: { label: 'Greedy', color: '#7B61D9', note: 'Drops one member at a time, each time the one the loss misses least', symbol: 'circle' },
  accuracy: { label: 'Best alone', color: '#2FA57E', note: 'Keeps the members that score highest alone', symbol: 'rect' },
  exhaustive: { label: 'Exhaustive', color: '#E0692B', note: 'Lowest loss over every subset', symbol: 'triangle' },
  random: { label: 'Random', color: '#5C5675', note: 'Mean of the saved seeds', symbol: 'circle', dashed: true },
}
export const selector = (key: string): Selector =>
  SELECTORS[key] ?? { label: key.replaceAll('_', ' '), color: '#3E80D2', note: 'No description in registry.ts', symbol: 'roundRect' }

/* ---- How to read a comparison over training seeds. The rules are in src/lutens/stats.py. ---- */

export const READINGS: Record<string, { label: string; tone: string; hint: string }> = {
  'one seed': { label: 'One seed', tone: 'idle', hint: 'One seed shows no spread, so it says nothing about other seeds.' },
  exploratory: { label: 'Exploratory', tone: 'warn', hint: 'With this few seeds the exact test cannot go below 5%, whatever the values are. It needs at least 6.' },
  'not shown': { label: 'Not shown', tone: 'idle', hint: 'The exact test, adjusted for all comparisons of this group, is above 5%. That is not proof of equality.' },
  supported: { label: 'Supported', tone: 'good', hint: 'The exact test, adjusted for all comparisons of this group, is at most 5%. It rests on development rows, not on a final test.' },
}

/* ---- What a pair of members can be compared by ---- */

export const PAIR_MEASURES: { key: 'agreement' | 'error_correlation' | 'rescue'; label: string; unit: string; note: string }[] = [
  { key: 'agreement', label: 'Agreement', unit: '%', note: 'How often two members give the same class. Tied classes share the vote.' },
  { key: 'error_correlation', label: 'Error correlation', unit: '', note: 'Whether two members are wrong on the same rows. Near 0 means that errors fall independently.' },
  { key: 'rescue', label: 'Adds', unit: ' points', note: 'Rows that the column member gets right and the row member gets wrong.' },
]

/* ---- Ways to combine member scores ---- */

export const COMBINERS: { key: string; label: string; note: string; ready: boolean }[] = [
  { key: 'sum', label: 'Sum', note: 'Baseline: an adder tree, no fitted weights', ready: true },
  { key: 'mean', label: 'Average', note: 'Predicts the same class as the sum', ready: true },
  { key: 'weighted', label: 'Weighted', note: 'Not implemented yet', ready: false },
  { key: 'stacking', label: 'Learned stacking', note: 'Not implemented yet', ready: false },
]

/* ---- Hardware ---- */

export const HARDWARE_METRICS: Metric<Hardware>[] = [
  { key: 'luts', label: 'LUTs', axis: 'LUTs', better: 'low', get: h => h.luts, format: count },
  { key: 'flip_flops', label: 'Flip-flops', axis: 'Flip-flops', better: 'low', get: h => h.flip_flops, format: count },
  { key: 'dsps', label: 'DSPs', axis: 'DSPs', better: 'low', get: h => h.dsps, format: count },
  { key: 'brams', label: 'BRAMs', axis: 'BRAMs', better: 'low', get: h => h.brams, format: count },
  { key: 'latency_cycles', label: 'Clocks', axis: 'Latency (clock cycles)', better: 'low', get: h => h.latency_cycles, format: count },
  { key: 'latency_ns', label: 'Latency', axis: 'Latency (ns)', better: 'low', get: h => h.latency_ns, format: v => (v === null ? '–' : `${decimal(v, 2)} ns`) },
  { key: 'fmax_mhz', label: 'Fmax', axis: 'Fmax (MHz)', better: 'high', get: h => h.fmax_mhz, format: v => (v === null ? '–' : `${count(v)} MHz`) },
  { key: 'throughput_per_s', label: 'Throughput', axis: 'Inferences per second', better: 'high', get: h => h.throughput_per_s, format: count },
]

/** Parts of a circuit, in the order data flows. Members stay grey, so the cost of combining them stands out. */
export const PARTS: Record<string, { label: string; color: string }> = {
  input_alignment: { label: 'Input alignment', color: '#D5D1E0' }, input_registers: { label: 'Input registers', color: '#D5D1E0' },
  neurons: { label: 'Neurons', color: '#A19BB5' }, member_registers: { label: 'Member registers', color: '#A19BB5' },
  output_alignment: { label: 'Output alignment', color: '#6C6684' },
  combiner: { label: 'Combiner', color: '#D1467F' },
  'outside members and combiner': { label: 'Outside members and combiner', color: '#D5D1E0' },
}
export const partLabel = (key: string) => PARTS[key]?.label ?? key.replaceAll('_', ' ').replace(/^./, c => c.toUpperCase())

export const STAGES: Record<Stage, { label: string; fill: 'hollow' | 'half' | 'solid'; note: string }> = {
  estimated: { label: 'Estimated', fill: 'hollow', note: 'From a formula, before any FPGA tool' },
  synthesized: { label: 'Synthesized', fill: 'half', note: 'Vivado, before placement' },
  placed_and_routed: { label: 'Placed and routed', fill: 'solid', note: 'Vivado, final circuit' },
}
