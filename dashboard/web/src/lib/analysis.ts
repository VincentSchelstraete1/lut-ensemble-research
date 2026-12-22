/** Pure functions behind the pages. They summarize saved numbers and never invent one. */
import type { Analysis, Hardware, Index, Num, PruningExperiment, PruningResult, Run, Stage } from './types'
import type { Metric } from './registry'
import { count } from './format'

export const readable = (index: Index): Run[] => index.runs.filter((r): r is Run => r.status !== 'unreadable')

/* ---- Filtering and sorting ---- */

export interface Filters {
  q: string; architecture: string; members: string; seed: string; status: string; epochs: string; source: string
}
export const NO_FILTERS: Filters = { q: '', architecture: '', members: '', seed: '', status: '', epochs: '', source: '' }

export function filterRuns(runs: Run[], f: Filters): Run[] {
  const words = f.q.toLowerCase().split(/\s+/).filter(Boolean)
  return runs.filter(r => {
    const text = [r.model, r.id, `n${r.members}`, `s${r.seed}`, r.protocol, r.dataset, r.status, ...r.architectures].join(' ').toLowerCase()
    return words.every(w => text.includes(w))
      && (!f.architecture || r.architectures.includes(f.architecture))
      && (!f.members || r.members === Number(f.members))
      && (!f.seed || r.seed === Number(f.seed))
      && (!f.status || r.status === f.status)
      && (!f.epochs || r.epochs_planned === Number(f.epochs))
      && (!f.source || r.source === f.source)
  })
}

/** Unknown values go last in both directions. */
export function sortBy<T>(items: T[], get: (item: T) => Num | string | undefined, descending: boolean): T[] {
  return [...items].sort((a, b) => {
    const x = get(a) ?? null, y = get(b) ?? null
    if (x === null || y === null) return x === y ? 0 : x === null ? 1 : -1
    const order = typeof x === 'string' ? x.localeCompare(String(y), undefined, { numeric: true }) : x - (y as number)
    return descending ? -order : order
  })
}

export const options = <T,>(items: T[], get: (item: T) => string | number | null | undefined): string[] =>
  [...new Set(items.map(get).filter(v => v !== null && v !== undefined).map(String))]
    .sort((a, b) => a.localeCompare(b, undefined, { numeric: true }))

/* ---- Comparable groups ---- */

export interface Cohort { key: string; label: string; runs: Run[]; smoke: boolean }

/** Runs that saw the same rows under the same budget. Only these are put in one chart. */
export function cohorts(runs: Run[]): Cohort[] {
  const groups = new Map<string, Run[]>()
  for (const r of runs) groups.set(r.cohort, [...(groups.get(r.cohort) ?? []), r])
  return [...groups].map(([key, list]) => {
    const r = list[0]
    const parts = [`${r.epochs_planned ?? '?'} epochs`, `${count(r.rows.train?.n)} training rows`]
    if (r.training.aggregation && r.training.aggregation !== 'sum') parts.push(String(r.training.aggregation))
    if (r.smoke) parts.push(r.dataset?.includes('OpenML') ? 'smoke, OpenML' : 'smoke')
    return { key, label: parts.join(' · '), runs: list, smoke: r.smoke }
  }).sort((a, b) => Number(a.smoke) - Number(b.smoke) || b.runs.length - a.runs.length)
}

/** Name of a model, with what makes it special if the same name was trained in several versions. */
export function modelNames(runs: Run[]): Map<string, string> {
  const variants = new Map<string, Map<string, Run>>()
  for (const r of runs) {
    const m = variants.get(r.model) ?? new Map<string, Run>()
    m.set(r.variant, r)
    variants.set(r.model, m)
  }
  const out = new Map<string, string>()
  for (const [model, versions] of variants)
    for (const [key, r] of versions)
      out.set(key, versions.size === 1 ? model
        : `${model} (${r.layout === 'single' ? 'plain network' : `${r.spec.shared_output_bitwidth ?? '?'}-bit scores`})`)
  return out
}

/** One finished run per model, size and seed. Repeats of a seed are not independent, so the newest is used. */
export function independent(runs: Run[]): { used: Run[]; repeats: number; unfinished: number } {
  const done = runs.filter(r => r.status === 'complete')
  const newest = new Map<string, Run>()
  for (const r of done) {
    const key = [r.variant, r.members, r.seed].join('|')
    const old = newest.get(key)
    if (!old || r.updated_at > old.updated_at) newest.set(key, r)
  }
  return { used: [...newest.values()], repeats: done.length - newest.size, unfinished: runs.length - done.length }
}

export interface Summary { n: number; mean: number; sd: Num; min: number; max: number }

/** Sample standard deviation, and only from two values on. */
export function summarize(values: Num[]): Summary | null {
  const v = values.filter((x): x is number => x !== null)
  if (!v.length) return null
  const mean = v.reduce((a, b) => a + b, 0) / v.length
  const sd = v.length < 2 ? null : Math.sqrt(v.reduce((a, b) => a + (b - mean) ** 2, 0) / (v.length - 1))
  return { n: v.length, mean, sd, min: Math.min(...v), max: Math.max(...v) }
}

export interface Group { variant: string; model: string; architecture: string; members: number; runs: Run[] }

export function groups(runs: Run[]): Group[] {
  const names = modelNames(runs), out = new Map<string, Group>()
  for (const r of runs) {
    const key = `${r.variant}|${r.members}`
    const g = out.get(key) ?? {
      variant: r.variant, model: names.get(r.variant)!, members: r.members, runs: [],
      architecture: r.architectures.length === 1 ? r.architectures[0] : 'Mixed',
    }
    g.runs.push(r)
    out.set(key, g)
  }
  return [...out.values()].sort((a, b) => a.model.localeCompare(b.model) || a.members - b.members)
}

/* ---- Pruning ---- */

export interface Point { keep: number; value: number; low: number; high: number; n: number }

/** Mean and range per number of kept members. Several entries exist only for random seeds. */
export function strategyCurve(p: PruningExperiment, selector: string, get: (r: PruningResult) => Num): Point[] {
  const by = new Map<number, number[]>()
  for (const r of p.results) {
    const v = r.selector === selector ? get(r) : null
    if (v !== null) by.set(r.keep, [...(by.get(r.keep) ?? []), v])
  }
  return [...by].sort((a, b) => a[0] - b[0]).map(([keep, v]) => {
    const s = summarize(v)!
    return { keep, value: s.mean, low: s.min, high: s.max, n: s.n }
  })
}

/** Search results over all subsets are a reference cloud, not a strategy. */
export const strategies = (p: PruningExperiment) =>
  [...new Set(p.results.map(r => r.selector))].filter(s => s !== 'unpruned' && s !== 'every subset')

/**
 * Ensembles trained directly at a smaller size, scored on the same explore rows.
 * Their validation accuracy would be a different set of rows, so it is not used.
 */
export function directBaselines(p: PruningExperiment, all: PruningExperiment[]) {
  const models = new Set(p.pool.map(m => m.model))
  return all.filter(o => o.id !== p.id && !o.withheld && o.smoke === p.smoke && o.combiner === p.combiner
    && o.explore_rows !== null && o.explore_rows === p.explore_rows && o.protocol === p.protocol
    && o.runs.length === 1 && o.pool.length <= p.pool.length && o.pool.every(m => models.has(m.model)))
    .flatMap(o => {
      const full = o.results.find(r => r.selector === 'unpruned')
      return full?.explore ? [{ keep: o.pool.length, accuracy: full.explore.accuracy, loss: full.explore.loss, label: o.labels[0], experiment: o.id }] : []
    })
    .filter((b, i, list) => list.findIndex(x => x.label === b.label && x.accuracy === b.accuracy) === i)
}

/** The directly trained ensembles of every size, this one included, and the mean over their seeds. */
export function directLine(p: PruningExperiment, all: PruningExperiment[]) {
  const others = directBaselines(p, all), own = p.results.find(r => r.selector === 'unpruned')?.explore
  const dots = own && others.length && p.checkpoints.length === 1
    ? [...others, { keep: p.pool.length, accuracy: own.accuracy, loss: own.loss, label: p.labels[0], experiment: p.id }] : others
  const found = dots.filter(d => d.accuracy !== null)
  const line = [...new Set(found.map(d => d.keep))].sort((a, b) => a - b)
    .map(keep => ({ keep, mean: summarize(found.filter(d => d.keep === keep).map(d => d.accuracy))!.mean }))
  return { dots: found, line }
}

export interface Tuned { selector: string; control: boolean; keep: number; epochs: number; rate: number; accuracy: Num; loss: Num; label: string }
/**
 * Fine-tuned ensembles that belong beside this experiment, scored on the same explore rows: members kept from this
 * very checkpoint, and as control whole ensembles of the same model that got extra epochs too.
 */
export function fineTuned(p: PruningExperiment, all: PruningExperiment[], runs: Run[]): Tuned[] {
  if (p.checkpoints.length !== 1 || p.explore_rows === null) return []
  const models = new Set(p.pool.map(m => m.model))
  const whole = new Set(all.filter(o => o.checkpoints.length === 1 && o.pool.length <= p.pool.length && o.pool.every(m => models.has(m.model))).map(o => o.checkpoints[0]))
  return all.flatMap(o => {
    const run = runs.find(r => r.id === o.runs[0]), start = run?.start, full = o.results.find(r => r.selector === 'unpruned')?.explore
    if (!run || !start || !full || o.withheld || o.runs.length !== 1 || o.smoke !== p.smoke || o.combiner !== p.combiner || o.protocol !== p.protocol || o.explore_rows !== p.explore_rows) return []
    const control = start.kept_members.length === start.trained_members
    if (control ? !whole.has(start.checkpoint_sha256) : start.checkpoint_sha256 !== p.checkpoints[0]) return []
    return [{ selector: start.selector.split(':')[0], control, keep: o.pool.length, epochs: Number(run.training.epochs), rate: Number(run.training.learning_rate), accuracy: full.accuracy, loss: full.loss, label: start.label }]
  })
}
/** The learning rate is named only where several were tried. */
export const tunedName = (t: Tuned, method: string, all: Tuned[]) =>
  `${t.control ? 'Trained directly' : method} + ${t.epochs} epochs${new Set(all.map(x => x.rate)).size > 1 ? `, rate ${t.rate}` : ''}`

/** The same checkpoints in the same order, so member numbers mean the same thing. */
export const sameMembers = (p: PruningExperiment, a: Analysis) =>
  !p.withheld && p.smoke === a.smoke && p.pool.length === a.pool.length && p.checkpoints.join() === a.checkpoints.join()

/** One line per size, largest first. Of several random choices the first seed is shown. */
export function selectionPath(p: PruningExperiment, method: string): PruningResult[] {
  const own = p.results.filter(r => r.selector === method), first = own[0]?.seed ?? null
  return [...p.results.filter(r => r.selector === 'unpruned'), ...own.filter(r => r.seed === first && r.keep < p.pool.length)]
    .sort((a, b) => b.keep - a.keep)
}

/** Accuracy kept and LUTs saved against the full ensemble, in percent. Unknown stays unknown. */
export const retention = (accuracy: Num | undefined, full: Num | undefined) => (accuracy == null || !full ? null : 100 * accuracy / full)
export const saving = (luts: Num | undefined, full: Num | undefined) => (luts == null || !full ? null : 100 * (1 - luts / full))

/* ---- Hardware ---- */

/** What the accuracy of a circuit rests on: the run's comparable group, or the explore rows of a pruning experiment. */
export function hardwareGroup(h: Hardware, index: Pick<Index, 'runs' | 'pruning'>): { key: string; label: string } | null {
  if (h.accuracy_role === 'explore') {
    const p = index.pruning.find(x => x.id === h.experiment)
    return p ? { key: `explore|${p.protocol}|${p.explore_rows}|${p.smoke}`, label: `Pruned, ${count(p.explore_rows)} explore rows${p.smoke ? ', smoke' : ''}` } : null
  }
  if (h.accuracy === null) return null   // such as a pruned circuit that was never measured
  const r = index.runs.find((x): x is Run => x.id === h.run && x.status !== 'unreadable')
  return r ? { key: r.cohort, label: `Whole runs, ${cohorts([r])[0].label}` } : null
}

/** Candidates that no other candidate beats on both accuracy and resource. Call it per stage. */
export function pareto(items: Hardware[], metric: Metric<Hardware>): Hardware[] {
  const sign = metric.better === 'low' ? 1 : -1
  const known = items.filter(h => h.accuracy !== null && metric.get(h) !== null)
  return known.filter(h => !known.some(o => {
    const cost = sign * metric.get(o)! - sign * metric.get(h)!, gain = o.accuracy! - h.accuracy!
    return cost <= 0 && gain >= 0 && (cost < 0 || gain > 0)
  })).sort((a, b) => metric.get(a)! - metric.get(b)!)
}

/** Whether all members share one architecture. Null when the record does not say. */
export const kindOf = (h: Pick<Hardware, 'architectures'>): 'same' | 'mixed' | null => (h.architectures.length ? (h.architectures.length > 1 ? 'mixed' : 'same') : null)

/** What gets its own frontier. Stages always do, because an estimate cannot beat a measurement. */
export type Split = 'stage' | 'kind' | 'architecture'
export function frontiers(items: Hardware[], metric: Metric<Hardware>, split: Split): { stage: Stage; key: string; line: Hardware[] }[] {
  const found = new Map<string, Hardware[]>()
  for (const h of items) {
    const key = split === 'stage' ? '' : split === 'kind' ? kindOf(h) : h.architectures.length ? h.architectures.join('+') : null
    if (key !== null) found.set(`${h.stage}|${key}`, [...(found.get(`${h.stage}|${key}`) ?? []), h])
  }
  return [...found].sort(([a], [b]) => a.localeCompare(b)).map(([k, own]) => ({ stage: k.split('|')[0] as Stage, key: k.split('|')[1], line: pareto(own, metric) }))
}

/** Whether a circuit stays within every budget. An unknown value cannot be said to fit. */
export function fits(h: Hardware, budgets: { metric: Metric<Hardware>; limit: number }[]): boolean {
  return budgets.every(({ metric, limit }) => { const v = metric.get(h); return v !== null && (metric.better === 'low' ? v <= limit : v >= limit) })
}

/** The most accurate circuit of each kind within the cost of every circuit on either frontier, per stage. */
export function sameAgainstMixed(items: Hardware[], metric: Metric<Hardware>): { stage: Stage; budget: number; same: Hardware | null; mixed: Hardware | null }[] {
  const lines = frontiers(items, metric, 'kind')
  return [...new Set(lines.map(l => l.stage))].flatMap(stage => {
    const own = (kind: string) => lines.find(l => l.stage === stage && l.key === kind)?.line ?? []
    const same = own('same'), mixed = own('mixed')
    if (!same.length || !mixed.length) return []
    const best = (line: Hardware[], limit: number) => line.filter(h => fits(h, [{ metric, limit }])).sort((a, b) => b.accuracy! - a.accuracy!)[0] ?? null
    const budgets = [...new Set([...same, ...mixed].map(h => metric.get(h)!))].sort((a, b) => a - b)
    return budgets.map(budget => ({ stage, budget, same: best(same, budget), mixed: best(mixed, budget) }))
  })
}

export type Resource = 'luts' | 'flip_flops'
export const partsOf = (h: Hardware, resource: Resource) => (resource === 'luts' ? h.components : h.component_flip_flops)
/** Parts that make up the whole circuit exactly, or null. Only then may they be stacked into one bar. */
export function addsUp(h: Hardware, resource: Resource): [string, number][] | null {
  const parts = Object.entries(partsOf(h, resource)).filter(([k]) => !k.includes('not in total')), total = h[resource]
  if (total === null || !parts.length || parts.some(([, v]) => v === null)) return null
  return Math.abs(parts.reduce((s, [, v]) => s + v!, 0) - total) < 0.5 ? (parts as [string, number][]) : null
}

/** One record per circuit. The same circuit can be listed once with the run and once with a pruning experiment. */
export const eachOnce = (items: Hardware[]) => {
  const seen = new Set<string>()
  return items.filter(h => { const k = `${h.circuit_key ?? h.id}|${h.stage}|${h.clock_period_ns}`; return !seen.has(k) && !!seen.add(k) })
}

/** Vivado results next to the estimate for the same weights and members. */
export function againstEstimate(items: Hardware[]): { tool: Hardware; estimate: Hardware }[] {
  const whole = items.filter(h => h.scope === 'circuit' && h.circuit_key)
  return whole.filter(h => h.stage !== 'estimated').flatMap(tool => {
    const same = whole.filter(h => h.stage === 'estimated' && h.circuit_key === tool.circuit_key)
    const estimate = same.find(h => h.flip_flops !== null) ?? same[0]
    return estimate ? [{ tool, estimate }] : []
  })
}

/* ---- Export ---- */

export interface Table { columns: string[]; rows: (string | number | null)[][] }

export function toCsv(t: Table): string {
  const cell = (v: string | number | null) => {
    if (v === null) return ''
    // A leading =, +, - or @ in text could run as a formula in a spreadsheet.
    const s = typeof v === 'string' && /^[=+\-@]/.test(v) ? `'${v}` : String(v)
    return /[",\n]/.test(s) ? `"${s.replaceAll('"', '""')}"` : s
  }
  return [t.columns, ...t.rows].map(row => row.map(cell).join(',')).join('\n') + '\n'
}
