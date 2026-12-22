/** Scientific figures shared by the pages and by Reports. */
import { useMemo } from 'react'
import { directBaselines, groups, modelNames, pareto, strategies, strategyCurve, summarize, type Table } from '../lib/analysis'
import { INK, lineChart, sizeChart, tradeoffChart, TRAIN, type DotSeries, type Line } from '../lib/charts'
import { count, decimal } from '../lib/format'
import { architecture, architectureOf, selector, sizeColor, STAGES, type Metric } from '../lib/registry'
import type { Epoch, Hardware, Num, PruningExperiment, Run, Stage } from '../lib/types'
import { Figure, type FigureProps } from './Figure'

type Extra = Partial<Pick<FigureProps, 'title' | 'note' | 'height' | 'exportSize'>>
const runLabel = (r: Run) => `${r.model}, size ${r.members}, seed ${r.seed}`

/** Dots are runs. The line joins the means, and whiskers show one standard deviation. */
export function BySize({ runs, metric, ...extra }: { runs: Run[]; metric: Metric<Run> } & Extra) {
  const { option, table } = useMemo(() => {
    const list = groups(runs), names = [...new Set(list.map(g => g.model))]
    const inMinutes = (v: number) => (metric.key === 'time' ? `${Number(v.toFixed(1))}` : metric.key === 'loss' ? decimal(v, 3) : metric.key === 'accuracy' ? `${Number(v.toFixed(2))}%` : count(v))
    const series: DotSeries[] = names.map((name, i) => {
      const own = list.filter(g => g.model === name), a = architecture(own[0].architecture)
      // A second model of the same architecture gets another step of the same hue.
      const earlier = names.slice(0, i).filter(n => list.find(g => g.model === n)!.architecture === own[0].architecture).length
      return {
        name, color: earlier ? a.ramp[3] : a.color, symbol: a.symbol,
        dots: own.flatMap(g => g.runs.flatMap(r => { const y = metric.get(r); return y === null ? [] : [{ x: g.members, y, label: runLabel(r) }] })),
        trend: own.flatMap(g => { const s = summarize(g.runs.map(metric.get)); return s ? [{ x: g.members, y: s.mean, low: s.sd === null ? null : s.mean - s.sd, high: s.sd === null ? null : s.mean + s.sd }] : [] }),
      }
    })
    const sizes = [...new Set([1, 4, 8, 16, ...runs.map(r => r.members)])].sort((a, b) => a - b)
    const table: Table = {
      columns: ['Model', 'Members', 'Seed', metric.axis],
      rows: list.flatMap(g => g.runs.map(r => [g.model, g.members, r.seed, metric.get(r)])),
    }
    return { option: sizeChart({ series, sizes, x: 'Ensemble size (members)', y: metric.axis, format: inMinutes, range: 'mean ± 1 SD', zero: metric.zero }), table }
  }, [runs, metric])
  return <Figure name={`${metric.key}-by-size`} title={`${metric.label} by ensemble size`} smoke={runs.some(r => r.smoke)} option={option} table={table} {...extra} />
}

export type CurveKey = 'val_accuracy' | 'val_loss' | 'train_loss' | 'lr'
export const CURVES: Record<CurveKey, { label: string; axis: string; format: (v: number) => string }> = {
  val_accuracy: { label: 'Validation accuracy', axis: 'Validation accuracy (%)', format: v => `${Number(v.toFixed(2))}%` },
  val_loss: { label: 'Validation loss', axis: 'Validation loss', format: v => decimal(v, 3) },
  train_loss: { label: 'Training loss', axis: 'Training loss', format: v => decimal(v, 3) },
  lr: { label: 'Learning rate', axis: 'Learning rate', format: v => (v === 0 ? '0' : v.toExponential(1)) },
}

/** One line per run. `by: size` colours by ensemble size, `by: run` gives each chosen run its own colour. */
export function LearningCurves({ runs, curves, field, by = 'size', ...extra }: {
  runs: Run[]; curves: Record<string, Epoch[]> | null; field: CurveKey; by?: 'size' | 'run'
} & Extra) {
  const { option, table } = useMemo(() => {
    const names = modelNames(runs), many = new Set(runs.map(r => r.variant)).size > 1
    const colors = ['#7B61D9', '#E0692B', '#2FA57E', '#3E80D2']
    const shown = runs.filter(r => curves?.[r.id]?.length)
    const lines: Line[] = shown.map(r => ({
      name: by === 'run' ? runLabel(r) : `${many ? `${names.get(r.variant)}, ` : ''}size ${r.members}`,
      detail: runLabel(r),
      color: by === 'run' ? colors[runs.indexOf(r) % colors.length] : sizeColor(architectureOf(r), r.members),
      points: curves![r.id].map(e => [e.epoch, e[field]]),
    }))
    const last = Math.max(0, ...shown.map(r => curves![r.id].length))
    const table: Table = {
      columns: ['Epoch', ...shown.map(runLabel)],
      rows: Array.from({ length: last }, (_, i) => [i + 1, ...shown.map(r => curves![r.id][i]?.[field] ?? null)]),
    }
    return { option: lineChart({ lines, x: 'Epoch', y: CURVES[field].axis, format: CURVES[field].format }), table }
  }, [runs, curves, field, by])
  return <Figure name={`curves-${field.replace('_', '-')}`} title={CURVES[field].label} smoke={runs.some(r => r.smoke)} option={option} table={table} {...extra} />
}

/** All curves of one run. */
export function RunCurve({ run, epochs, kind, ...extra }: { run: Run; epochs: Epoch[]; kind: 'accuracy' | 'loss' | 'lr' } & Extra) {
  const { option, table, title } = useMemo(() => {
    const color = architectureOf(run).color, best = run.best
    const at = (f: keyof Epoch) => epochs.map(e => [e.epoch, e[f]] as [number, Num])
    if (kind === 'accuracy') return {
      title: 'Validation accuracy',
      option: lineChart({
        lines: [{ name: 'Validation accuracy', color, points: at('val_accuracy'), wash: true, mark: best?.epoch && best.accuracy !== null ? { x: best.epoch, y: best.accuracy, label: `${best.accuracy.toFixed(2)}%` } : undefined }],
        x: 'Epoch', y: 'Accuracy (%)', format: CURVES.val_accuracy.format,
      }),
      table: { columns: ['Epoch', 'Validation accuracy (%), ties shared', 'Validation accuracy (%), argmax', 'Tied rows'], rows: epochs.map(e => [e.epoch, e.val_accuracy, e.val_accuracy_argmax, e.ties]) },
    }
    if (kind === 'loss') return {
      title: 'Loss',
      option: lineChart({ lines: [{ name: 'Training', color: TRAIN, points: at('train_loss') }, { name: 'Validation', color, points: at('val_loss') }], x: 'Epoch', y: 'Loss', format: v => decimal(v, 3) }),
      table: { columns: ['Epoch', 'Training loss', 'Validation loss'], rows: epochs.map(e => [e.epoch, e.train_loss, e.val_loss]) },
    }
    return {
      title: 'Learning rate',
      option: lineChart({ lines: [{ name: 'Learning rate', color, points: at('lr') }], x: 'Epoch', y: 'Rate at epoch start', format: CURVES.lr.format }),
      table: { columns: ['Epoch', 'Learning rate'], rows: epochs.map(e => [e.epoch, e.lr]) },
    }
  }, [run, epochs, kind])
  return <Figure name={`${run.folder}-${kind}`} title={title} smoke={run.smoke} option={option} table={table} {...extra} />
}

/** Accuracy against the number of kept members, per strategy, with directly trained ensembles beside it. */
export function PruningCurve({ experiment, all, role, ...extra }: {
  experiment: PruningExperiment; all: PruningExperiment[]; role: 'explore' | 'select'
} & Extra) {
  const { option, table } = useMemo(() => {
    const get = (r: { explore: { accuracy: Num } | null; select: { accuracy: Num } | null }) => r[role]?.accuracy ?? null
    const full = experiment.results.find(r => r.selector === 'unpruned')
    const end = full && get(full) !== null ? [{ keep: full.keep, value: get(full)!, low: get(full)!, high: get(full)!, n: 1 }] : []
    const direct = role === 'explore' ? directBaselines(experiment, all).filter(b => b.accuracy !== null) : []
    const curves = strategies(experiment).map(s => ({ s, points: [...strategyCurve(experiment, s, get), ...end] }))
    const series: DotSeries[] = curves.map(({ s, points }) => ({
      name: selector(s).label, color: selector(s).color, symbol: selector(s).symbol, dashed: selector(s).dashed, dots: [], hideDots: true,
      trend: points.map(p => ({ x: p.keep, y: p.value, low: p.n > 1 ? p.low : null, high: p.n > 1 ? p.high : null })),
    }))
    if (direct.length) series.push({ name: 'Trained directly', color: INK, symbol: 'diamond', dots: direct.map(b => ({ x: b.keep, y: b.accuracy!, label: b.label, detail: 'trained at this size' })) })
    const sizes = [...new Set([...curves.flatMap(c => c.points.map(p => p.keep)), ...direct.map(b => b.keep)])].sort((a, b) => a - b)
    const table: Table = {
      columns: ['Strategy', 'Kept', 'Accuracy (%)', 'Lowest', 'Highest', 'Choices'],
      rows: [...curves.flatMap(({ s, points }) => points.map(p => [selector(s).label, p.keep, p.value, p.low, p.high, p.n])), ...direct.map(b => ['Trained directly', b.keep, b.accuracy, b.accuracy, b.accuracy, 1])],
    }
    return { option: sizeChart({ series, sizes, x: 'Members kept', y: 'Accuracy (%)', format: v => `${Number(v.toFixed(2))}%`, range: 'lowest to highest' }), table }
  }, [experiment, all, role])
  return <Figure name={`pruning-${experiment.folder}`} title="Accuracy by members kept" smoke={experiment.smoke} option={option} table={table} {...extra} />
}

/** Accuracy against one resource. Frontiers are drawn per stage, because estimates and tool results differ in kind. */
export function Tradeoff({ items, metric, log, limit, ...extra }: { items: Hardware[]; metric: Metric<Hardware>; log: boolean; limit: Num } & Extra) {
  const { option, table } = useMemo(() => {
    const shown = items.filter(h => h.accuracy !== null && metric.get(h) !== null && (!log || metric.get(h)! > 0))
    const keys = [...new Set(shown.map(h => `${h.architecture ?? ''}|${h.stage}`))].sort()
    const series: DotSeries[] = keys.map(k => {
      const [arch, stage] = k.split('|'), a = architecture(arch)
      return {
        name: `${a.label}, ${STAGES[stage as Stage].label.toLowerCase()}`, color: a.color, symbol: a.symbol, fill: STAGES[stage as Stage].fill,
        dots: shown.filter(h => `${h.architecture ?? ''}|${h.stage}` === k).map(h => ({ x: metric.get(h)!, y: h.accuracy!, label: h.label, detail: `accuracy, ${h.accuracy_role} rows` })),
      }
    })
    const stages = [...new Set(shown.map(h => h.stage))]
    const best = new Set<string>()
    const frontier = stages.map(s => {
      const line = pareto(shown.filter(h => h.stage === s), metric)
      line.forEach(h => best.add(h.id))
      return { name: `Pareto, ${STAGES[s].label.toLowerCase()}`, points: line.map(h => [metric.get(h)!, h.accuracy!] as [number, number]) }
    })
    const table: Table = {
      columns: ['Circuit', 'Stage', metric.axis, 'Accuracy (%)', 'Accuracy rows', 'On frontier'],
      rows: shown.map(h => [h.label, STAGES[h.stage].label, metric.get(h), h.accuracy, h.accuracy_role, best.has(h.id) ? 'yes' : 'no']),
    }
    return { option: tradeoffChart({ series, frontier, x: metric.axis, y: 'Accuracy (%)', log, limit, formatX: v => (metric.key === 'latency_ns' ? decimal(v, 2) : count(v)), formatY: v => `${Number(v.toFixed(2))}%` }), table }
  }, [items, metric, log, limit])
  return <Figure name={`accuracy-${metric.key}`} title={`Accuracy against ${metric.label === 'LUTs' ? 'LUTs' : metric.label.toLowerCase()}`} smoke={items.some(h => h.smoke)} option={option} table={table} height={400} {...extra} />
}

