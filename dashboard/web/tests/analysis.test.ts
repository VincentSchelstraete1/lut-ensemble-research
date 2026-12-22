import { describe, expect, test } from 'vitest'
import { cohorts, directBaselines, filterRuns, groups, hardwareGroup, independent, modelNames, NO_FILTERS, pareto, sortBy, strategyCurve, summarize, toCsv } from '../src/lib/analysis'
import { sizeChart } from '../src/lib/charts'
import { chartSvg } from '../src/lib/echarts'
import { count, percent } from '../src/lib/format'
import { HARDWARE_METRICS } from '../src/lib/registry'
import type { PruningExperiment } from '../src/lib/types'
import { hardware, run } from './make'

describe('filtering and sorting', () => {
  const runs = [run(), run({ id: 'a~b~logic', model: 'LogicNet-S', architectures: ['logicnets'], members: 8, seed: 1102, status: 'running' })]
  test('fields and search words combine', () => {
    expect(filterRuns(runs, NO_FILTERS)).toHaveLength(2)
    expect(filterRuns(runs, { ...NO_FILTERS, architecture: 'logicnets' }).map(r => r.model)).toEqual(['LogicNet-S'])
    expect(filterRuns(runs, { ...NO_FILTERS, members: '4', status: 'running' })).toEqual([])
    expect(filterRuns(runs, { ...NO_FILTERS, q: 'logic S1102' })).toHaveLength(1)
  })
  test('unknown values go last in both directions, and zero is a value', () => {
    const items = [{ v: null }, { v: 2 }, { v: 0 }]
    expect(sortBy(items, i => i.v, false).map(i => i.v)).toEqual([0, 2, null])
    expect(sortBy(items, i => i.v, true).map(i => i.v)).toEqual([2, 0, null])
  })
})

describe('comparisons', () => {
  test('runs with other rows or budgets form their own group, smoke last', () => {
    const list = cohorts([run({ cohort: 'smoke', smoke: true }), run({ cohort: 'smoke', smoke: true }), run()])
    expect(list.map(c => [c.key, c.runs.length])).toEqual([['c1', 1], ['smoke', 2]])
  })
  test('unfinished runs and repeated seeds do not enter the mean', () => {
    const newest = run({ id: 'new', updated_at: 2000 })
    const r = independent([run(), newest, run({ seed: 1102, status: 'running' })])
    expect(r).toEqual({ used: [newest], repeats: 1, unfinished: 1 })
  })
  test('deviation is the sample one, and unknown for one value', () => {
    expect(summarize([1, 3, null])).toEqual({ n: 2, mean: 2, sd: Math.SQRT2, min: 1, max: 3 })
    expect(summarize([5])!.sd).toBeNull()
    expect(summarize([null])).toBeNull()
  })
  test('versions of one model are named apart and grouped apart', () => {
    const plain = run({ variant: 'v2', layout: 'single' })
    expect([...modelNames([run(), plain]).values()]).toEqual(['NeuraLUT-XS (3-bit scores)', 'NeuraLUT-XS (plain network)'])
    expect(groups([run(), plain])).toHaveLength(2)
    expect(modelNames([run()]).get('v1')).toBe('NeuraLUT-XS')
  })
})

describe('pruning', () => {
  const scores = (accuracy: number) => ({ accuracy, accuracy_argmax: accuracy, loss: 1, macro_auc: null })
  const experiment = (over: Partial<PruningExperiment>) => ({
    id: 'p', smoke: false, withheld: false, combiner: 'sum', explore_rows: 100, protocol: 'p1', runs: ['r'], labels: ['big'],
    pool: Array.from({ length: 4 }, () => ({ model: 'NeuraLUT-XS' })), results: [], ...over,
  } as unknown as PruningExperiment)
  test('random seeds become a mean with its range', () => {
    const p = experiment({ results: [60, 70].map((a, seed) => ({ selector: 'random', seed, keep: 2, members: [0, 1], select: null, explore: scores(a), luts: null })) })
    expect(strategyCurve(p, 'random', r => r.explore!.accuracy)).toEqual([{ keep: 2, value: 65, low: 60, high: 70, n: 2 }])
  })
  test('direct baselines need the same split, rows, model and combiner', () => {
    const full = { selector: 'unpruned', seed: null, keep: 2, members: [0, 1], select: null, explore: scores(66), luts: null }
    const small = { id: 's', labels: ['small'], pool: [{ model: 'NeuraLUT-XS' }, { model: 'NeuraLUT-XS' }], results: [full] } as unknown as Partial<PruningExperiment>
    const p = experiment({}), found = (over: Partial<PruningExperiment>) => directBaselines(p, [p, experiment({ ...small, ...over })]).length
    expect(found({})).toBe(1)
    for (const other of [{ protocol: 'p2' }, { explore_rows: 99 }, { combiner: 'mean' }, { smoke: true }, { withheld: true }]) expect(found(other)).toBe(0)
  })
})

describe('hardware', () => {
  const luts = HARDWARE_METRICS.find(m => m.key === 'luts')!
  test('the frontier skips beaten and unknown circuits', () => {
    const items = [hardware({ id: 'cheap', luts: 50, accuracy: 60 }), hardware({ id: 'beaten', luts: 200, accuracy: 59 }), hardware({ id: 'best', luts: 100, accuracy: 70 }), hardware({ id: 'unknown', luts: null, accuracy: 99 })]
    expect(pareto(items, luts).map(h => h.id)).toEqual(['cheap', 'best'])
  })
  test('circuits from different budgets are kept apart', () => {
    const data = { runs: [run(), run({ id: 'long', cohort: 'c300' })], pruning: [] }
    const key = (id: string | null) => hardwareGroup(hardware({ run: id }), data)?.key
    expect([key('a~b~x-1'), key('long'), key(null)]).toEqual(['c1', 'c300', undefined])
  })
  test('unknown is a dash, zero is zero', () => {
    for (const m of HARDWARE_METRICS) expect(m.format(null)).toBe('–')
    expect(count(0)).toBe('0')
    expect(percent(null)).toBe('–')
  })
})

test('CSV quotes text, keeps unknown values empty and disarms formulas', () => {
  expect(toCsv({ columns: ['a', 'b'], rows: [['x, "y"', null], ['=SUM(1)', -2]] })).toBe('a,b\n"x, ""y""",\n\'=SUM(1),-2\n')
})

test('an exported figure draws every series, its legend and its axis title in the right colour', () => {
  const series = [['Greedy', '#7B61D9'], ['Random', '#8B859C']].map(([name, color], i) => ({
    name, color, symbol: 'circle', dots: [], hideDots: true, trend: [{ x: 1, y: 60 + i, low: 58, high: 64 }, { x: 2, y: 65 + i, low: null, high: null }],
  }))
  const svg = chartSvg(sizeChart({ series, sizes: [1, 2], x: 'Members kept', y: 'Accuracy (%)', format: v => `${v}%`, range: 'range' }), 600, 300)
  for (const word of ['Greedy', 'Random', 'Members kept', 'Accuracy (%)']) expect(svg).toContain(word)
  // The library falls back to its own palette when a series has no colour. #5070dd is its first one.
  expect(svg.toLowerCase()).toContain('#7b61d9')
  expect(svg.toLowerCase()).not.toContain('#5070dd')
})

test('a narrow export shows its whole legend and says when it holds smoke tests', () => {
  const names = ['Best alone', 'Greedy', 'Random', 'Exhaustive', 'Trained directly', 'Another method']
  const series = names.map(name => ({ name, color: '#7B61D9', symbol: 'circle', dots: [], hideDots: true, trend: [{ x: 1, y: 60, low: null, high: null }] }))
  const option = sizeChart({ series, sizes: [1, 2], x: 'Members kept', y: 'Accuracy (%)', format: v => `${v}%`, range: 'range' })
  const svg = chartSvg(option, 360, 260, 'smoke test, not a result')
  for (const word of [...names, 'Members kept (smoke test, not a result)']) expect(svg).toContain(word)
  expect(chartSvg(option, 360, 260)).not.toContain('smoke')
})
