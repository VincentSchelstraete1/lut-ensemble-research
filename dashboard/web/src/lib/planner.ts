/** Turns choices into the text of a plan file. Nothing is saved: the file in plans/ is the only record. */
import type { ExperimentPlan, PlannedRun } from './types'

export interface Draft {
  name: string; question: string; hypothesis: string; decision: string; configs: string[]; members: string; seeds: string
  epochs: string; layout: string; smoke: boolean
}

/** Whole numbers from 1 on, each once, or null if anything else is written there. */
export function numbers(text: string): number[] | null {
  const parts = text.split(/[\s,]+/).filter(Boolean)
  if (!parts.length || parts.some(p => !/^[1-9]\d*$/.test(p))) return null
  return [...new Set(parts.map(Number))]
}

export const fileName = (name: string) => name.trim().toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')

/** What stops this draft from being a plan. */
export function faults(d: Draft): string[] {
  return [
    !fileName(d.name) && 'Give the plan a name.',
    !d.configs.length && 'Pick at least one model.',
    !numbers(d.members) && 'Ensemble sizes must be whole numbers.',
    !numbers(d.seeds) && 'Seeds must be whole numbers.',
    numbers(d.epochs)?.length !== 1 && !(d.smoke && !d.epochs.trim()) && 'Epochs must be one whole number.',
  ].filter((x): x is string => !!x)
}

export function planYaml(d: Draft): string {
  // A JSON string is also a valid YAML string, so any text is safe.
  const texts = (['question', 'hypothesis', 'decision'] as const).filter(k => d[k].trim()).map(k => `${k}: ${JSON.stringify(d[k].trim())}`)
  return [
    ...texts,
    `out: runs/${fileName(d.name)}`,
    `configs: [${d.configs.join(', ')}]`,
    `members: [${numbers(d.members)!.join(', ')}]`,
    `seeds: [${numbers(d.seeds)!.join(', ')}]`,
    ...(d.epochs.trim() ? [`epochs: ${numbers(d.epochs)![0]}`] : []),
    ...(d.layout === 'hybrid' ? [] : [`layout: ${d.layout}`]),
    ...(d.smoke ? ['smoke: true'] : []),
  ].join('\n') + '\n'
}

/** Not started, and no equal run found in any shown folder. */
export const isMissing = (r: PlannedRun) => r.status === 'planned' && !r.elsewhere

export function progress(p: ExperimentPlan) {
  const count = (f: (r: PlannedRun) => boolean) => p.items.filter(f).length
  return {
    total: p.items.length, done: count(r => r.status === 'complete'), missing: count(isMissing),
    elsewhere: count(r => r.status === 'planned' && !!r.elsewhere),
    started: count(r => !['complete', 'planned'].includes(r.status)),
  }
}
