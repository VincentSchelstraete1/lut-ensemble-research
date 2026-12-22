/** Scientific figures shared by the pages and by Reports. */
import { useMemo } from 'react'
import { addsUp, directLine, fineTuned, frontiers, groups, modelNames, strategies, strategyCurve, summarize, tunedName, type Resource, type Split, type Table } from '../lib/analysis'
import { AMOUNT, barChart, heatChart, INK, lineChart, sizeChart, SIGNED, stackChart, tradeoffChart, TRAIN, type DotSeries, type Line } from '../lib/charts'
import { correlation, count, decimal } from '../lib/format'
import { architecture, architectureOf, PAIR_MEASURES, partLabel, PARTS, selector, sizeColor, STAGES, type Metric } from '../lib/registry'
import type { Analysis, Epoch, Hardware, Num, PruningExperiment, Run, Stage } from '../lib/types'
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
export function PruningCurve({ experiment, all, runs, role, ...extra }: {
  experiment: PruningExperiment; all: PruningExperiment[]; runs: Run[]; role: 'explore' | 'select'
} & Extra) {
  const { option, table } = useMemo(() => {
    const get = (r: { explore: { accuracy: Num } | null; select: { accuracy: Num } | null }) => r[role]?.accuracy ?? null
    const full = experiment.results.find(r => r.selector === 'unpruned')
    const end = full && get(full) !== null ? [{ keep: full.keep, value: get(full)!, low: get(full)!, high: get(full)!, n: 1 }] : []
    const { dots: direct, line } = role === 'explore' ? directLine(experiment, all) : { dots: [], line: [] }
    const curves = strategies(experiment).map(s => ({ s, points: [...strategyCurve(experiment, s, get), ...end] }))
    const series: DotSeries[] = curves.map(({ s, points }) => ({
      name: selector(s).label, color: selector(s).color, symbol: selector(s).symbol, dashed: selector(s).dashed, dots: [], hideDots: true,
      trend: points.map(p => ({ x: p.keep, y: p.value, low: p.n > 1 ? p.low : null, high: p.n > 1 ? p.high : null })),
    }))
    if (direct.length) series.push({ name: 'Trained directly', color: INK, symbol: 'diamond', trend: line.map(t => ({ x: t.keep, y: t.mean, low: null, high: null })), dots: direct.map(b => ({ x: b.keep, y: b.accuracy!, label: b.label, detail: 'trained at this size' })) })
    const tuned = role === 'explore' ? fineTuned(experiment, all, runs).filter(t => t.accuracy !== null) : []
    const named = tuned.map(t => ({ ...t, name: tunedName(t, selector(t.selector).label, tuned) }))
    for (const name of [...new Set(named.map(t => t.name))]) {
      const own = named.filter(t => t.name === name), look = own[0].control ? { color: INK, symbol: 'diamond' } : selector(own[0].selector)
      series.push({ name, color: look.color, symbol: look.symbol, fill: 'hollow', dots: own.map(t => ({ x: t.keep, y: t.accuracy!, label: t.label, detail: 'after fine-tuning' })) })
    }
    const sizes = [...new Set([...curves.flatMap(c => c.points.map(p => p.keep)), ...direct.map(b => b.keep), ...named.map(t => t.keep)])].sort((a, b) => a - b)
    const table: Table = {
      columns: ['Strategy', 'Kept', 'Accuracy (%)', 'Lowest', 'Highest', 'Choices'],
      rows: [...curves.flatMap(({ s, points }) => points.map(p => [selector(s).label, p.keep, p.value, p.low, p.high, p.n])), ...direct.map(b => ['Trained directly', b.keep, b.accuracy, b.accuracy, b.accuracy, 1]), ...named.map(t => [t.name, t.keep, t.accuracy, t.accuracy, t.accuracy, 1])],
    }
    return { option: sizeChart({ series, sizes, x: 'Members kept', y: 'Accuracy (%)', format: v => `${Number(v.toFixed(2))}%`, range: 'lowest to highest' }), table }
  }, [experiment, all, runs, role])
  return <Figure name={`pruning-${experiment.folder}`} title="Accuracy by members kept" smoke={experiment.smoke} option={option} table={table} {...extra} />
}

/** Accuracy against one resource. Frontiers are drawn per stage, because estimates and tool results differ in kind. */
const KINDS = { same: { label: 'one architecture', color: INK }, mixed: { label: 'mixed', color: architecture('Mixed').color } }

export function Tradeoff({ items, metric, log, limit, split = 'stage', ...extra }: { items: Hardware[]; metric: Metric<Hardware>; log: boolean; limit: Num; split?: Split } & Extra) {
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
    const lines = frontiers(shown, metric, split), best = new Set(lines.flatMap(l => l.line.map(h => h.id)))
    const frontier = lines.map(({ stage, key, line }) => {
      const mixed = key.includes('+'), who = split === 'stage' ? null : split === 'kind' ? KINDS[key as 'same' | 'mixed'] : { label: mixed ? key.split('+').map(k => architecture(k).label).join(' + ') : architecture(key).label, color: architecture(mixed ? 'Mixed' : key).color }
      return {
        name: `Frontier, ${who ? `${who.label}, ` : ''}${STAGES[stage].label.toLowerCase()}`, color: who?.color, dashed: stage === 'estimated' && lines.some(l => l.stage !== 'estimated'),
        points: line.map(h => [metric.get(h)!, h.accuracy!] as [number, number]),
      }
    })
    const table: Table = {
      columns: ['Circuit', 'Stage', metric.axis, 'Accuracy (%)', 'Accuracy rows', 'On frontier'],
      rows: shown.map(h => [h.label, STAGES[h.stage].label, metric.get(h), h.accuracy, h.accuracy_role, best.has(h.id) ? 'yes' : 'no']),
    }
    return { option: tradeoffChart({ series, frontier, x: metric.axis, y: 'Accuracy (%)', log, limit, formatX: v => (metric.key === 'latency_ns' ? decimal(v, 2) : count(v)), formatY: v => `${Number(v.toFixed(2))}%` }), table }
  }, [items, metric, log, limit, split])
  return <Figure name={`accuracy-${metric.key}`} title={`Accuracy against ${{ luts: 'LUTs', dsps: 'DSPs', brams: 'BRAMs', fmax_mhz: 'Fmax', latency_cycles: 'latency in clocks' }[metric.key] ?? metric.label.toLowerCase()}`} smoke={items.some(h => h.smoke)} option={option} table={table} height={400} {...extra} />
}

/** Where the resources of complete circuits go. Takes only circuits whose parts add up. */
export function CostParts({ items, resource, ...extra }: { items: Hardware[]; resource: Resource } & Extra) {
  const { option, table } = useMemo(() => {
    // Runs with other budgets can share a label. Their folder tells them apart.
    const names = items.map(h => (h.run && items.some(o => o !== h && o.label === h.label) ? `${h.label}, ${h.run.split('~').slice(1).join('/')}` : h.label))
    const parts = items.map(h => new Map(addsUp(h, resource)!)), used = [...new Set(parts.flatMap(p => [...p.keys()]))]
    const order = Object.keys(PARTS), at = (k: string) => (order.indexOf(k) + 1 || order.length + 1)
    const keys = used.sort((a, b) => at(a) - at(b)), unit = resource === 'luts' ? 'LUTs' : 'Flip-flops'
    const table: Table = {
      columns: ['Circuit', `Complete circuit (${unit})`, ...keys.map(partLabel), 'Combiner share (%)'],
      rows: items.map((h, i) => [names[i], h[resource], ...keys.map(k => parts[i].get(k) ?? null), h[resource] ? (100 * (parts[i].get('combiner') ?? 0)) / h[resource]! : null]),
    }
    return { option: stackChart({ names, x: unit, parts: keys.map(k => ({ name: partLabel(k), color: PARTS[k]?.color ?? TRAIN, values: parts.map(p => p.get(k) ?? 0) })) }), table }
  }, [items, resource])
  return <Figure name={`parts-${resource}`} title={`Where the ${resource === 'luts' ? 'LUTs' : 'flip-flops'} go`} smoke={items.some(h => h.smoke)} option={option} table={table} height={96 + 34 * items.length} exportSize={[680, 110 + 34 * items.length]} {...extra} />
}

/* ---- One analyzed ensemble. All on selection rows. ---- */

type Analyzed = { analysis: Analysis } & Extra
const memberNames = (a: Analysis) => a.pool.map((_, i) => `#${i}`)

export function MemberAccuracy({ analysis: a, ...extra }: Analyzed) {
  const { option, table } = useMemo(() => {
    const kinds = [...new Set(a.pool.map(m => m.architecture))]
    const groups = kinds.map(k => ({ name: architecture(k).label, color: architecture(k).color, values: a.members.map((m, i) => (a.pool[i].architecture === k ? m.accuracy : null)) }))
    const table: Table = {
      columns: ['Member', 'Architecture', 'Accuracy alone (%)', 'Loss alone', 'Tied rows (%)'],
      rows: [...a.members.map((m, i) => [`#${i}`, architecture(a.pool[i].architecture).label, m.accuracy, m.loss, m.tied_rows]), ['All together', null, a.ensemble.accuracy, a.ensemble.loss, null]],
    }
    return { option: barChart({ names: a.pool.map((_, i) => (a.pool.length > 10 ? `${i}` : `#${i}`)), groups, x: 'Member', y: 'Accuracy alone (%)', format: v => `${v}%`, reference: { y: a.ensemble.accuracy, label: `all together ${a.ensemble.accuracy.toFixed(1)}%` } }), table }
  }, [a])
  return <Figure name={`members-${a.folder}`} title="Accuracy of each member" smoke={a.smoke} option={option} table={table} {...extra} />
}

export function PairTable({ analysis: a, measure, ...extra }: Analyzed & { measure: (typeof PAIR_MEASURES)[number]['key'] }) {
  const { option, table, title } = useMemo(() => {
    const m = PAIR_MEASURES.find(x => x.key === measure)!, names = memberNames(a), signed = measure === 'error_correlation'
    const values = a.pairs[measure].map((row, i) => row.map((v, j) => (i === j ? null : v)))   // a member compared with itself says nothing
    const known = values.flat().filter((v): v is number => v !== null)
    const show = (v: number) => (signed ? correlation(v, a.pool.length > 10) : v.toFixed(a.pool.length > 10 ? 0 : 1))
    return {
      title: { agreement: 'Agreement between members', error_correlation: 'Correlation of errors', rescue: 'What another member adds' }[measure],
      option: heatChart({
        rows: names, columns: names, values, short: show, x: measure === 'rescue' ? 'Member that adds' : 'Member', y: measure === 'rescue' ? 'To member' : 'Member',
        // Correlations use the whole fixed scale, so pages can be compared. Amounts start at zero.
        colors: signed ? SIGNED : AMOUNT, low: signed ? -1 : 0, high: signed ? 1 : measure === 'agreement' ? 100 : Math.max(1, ...known),
        tip: (i, j, v) => ({ title: `Members ${names[i]} and ${names[j]}`, value: `${signed ? v.toFixed(3) : v.toFixed(2)}${m.unit}`, label: measure === 'rescue' ? `${names[j]} is right where ${names[i]} is not` : m.label.toLowerCase() }),
      }),
      table: { columns: ['Member', ...names], rows: values.map((row, i) => [names[i], ...row]) } as Table,
    }
  }, [a, measure])
  return <Figure name={`pairs-${measure.replace('_', '-')}-${a.folder}`} title={title} smoke={a.smoke} option={option} table={table} {...extra} />
}

export function RecallByClass({ analysis: a, ...extra }: Analyzed) {
  const { option, table } = useMemo(() => {
    const rows = ['All', ...memberNames(a)], values = [a.ensemble.recall, ...a.members.map(m => m.recall)]
    return {
      option: heatChart({
        rows, columns: a.classes, values, x: 'True class', y: 'Member', colors: AMOUNT, low: 0, high: 100, short: v => v.toFixed(a.pool.length > 10 ? 0 : 1),
        tip: (i, j, v) => ({ title: i ? `Member ${rows[i]}` : 'All together', value: `${v.toFixed(2)}%`, label: `of class ${a.classes[j]} recognized` }),
      }),
      table: { columns: ['Member', ...a.classes.map(c => `${c} (%)`)], rows: values.map((v, i) => [rows[i], ...v]) } as Table,
    }
  }, [a])
  return <Figure name={`classes-${a.folder}`} title="Accuracy per class" smoke={a.smoke} option={option} table={table} {...extra} />
}

export function Confusion({ analysis: a, member, ...extra }: Analyzed & { member: number | null }) {
  const { option, table } = useMemo(() => {
    const values = member === null ? a.ensemble.confusion : a.members[member].confusion
    return {
      option: heatChart({
        rows: a.classes, columns: a.classes, values, x: 'Predicted class', y: 'True class', colors: AMOUNT, low: 0, high: 100, short: v => v.toFixed(1),
        tip: (i, j, v) => ({ title: `True class ${a.classes[i]}`, value: `${v.toFixed(2)}%`, label: i === j ? 'recognized' : `taken for ${a.classes[j]}` }),
      }),
      table: { columns: ['True class', ...a.classes.map(c => `as ${c} (%)`)], rows: values.map((v, i) => [a.classes[i], ...v]) } as Table,
    }
  }, [a, member])
  return <Figure name={`confusion-${member === null ? 'all' : member}-${a.folder}`} title={member === null ? 'Confusion of all members together' : `Confusion of member #${member}`} smoke={a.smoke} option={option} table={table} {...extra} />
}
