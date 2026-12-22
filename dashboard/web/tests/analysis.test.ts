import { readFileSync } from 'node:fs'
import { describe, expect, test } from 'vitest'
import { addsUp, againstEstimate, cohorts, directBaselines, directLine, eachOnce, filterRuns, fineTuned, tunedName, fits, frontiers, groups, hardwareGroup, independent, modelNames, NO_FILTERS, pareto, retention, sameAgainstMixed, sameMembers, saving, selectionPath, sortBy, strategyCurve, summarize, toCsv, type Split } from '../src/lib/analysis'
import { AMOUNT, barChart, heatChart, inkOn, shade, SIGNED, sizeChart } from '../src/lib/charts'
import { chartSvg } from '../src/lib/echarts'
import { correlation, count, percent } from '../src/lib/format'
import { faults, fileName, isMissing, numbers, planYaml, progress, type Draft } from '../src/lib/planner'
import { HARDWARE_METRICS } from '../src/lib/registry'
import type { Hardware, PruningExperiment } from '../src/lib/types'
import { analysis, hardware, plan, planned, pruned, run } from './make'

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
  test('fine-tuned results sit beside their own checkpoint, and controls beside every larger ensemble', () => {
    const start = (selector: string, checkpoint_sha256: string, kept: number, of: number) => ({ selector, checkpoint_sha256, kept_members: Array.from({ length: kept }, (_, i) => i), trained_members: of, trained_epochs: 100, label: checkpoint_sha256 })
    const training = { epochs: 20, learning_rate: 0.0003 }
    const big = pruned({ id: 'big', checkpoints: ['B'], runs: ['big'] }), one = pruned().pool.slice(0, 1)
    const small = pruned({ id: 'small', checkpoints: ['S'], runs: ['small'], pool: one })
    const tuned = (id: string) => pruned({ id, checkpoints: [id], runs: [id], pool: one.map(m => ({ ...m, model: id })), results: [{ ...pruned().results[0], keep: 1, members: [0] }] })
    const runs = [run({ id: 'big' }), run({ id: 'small' }), run({ id: 'mine', training, start: start('random:seed=0', 'B', 1, 2) }), run({ id: 'other', training, start: start('greedy', 'X', 1, 2) }), run({ id: 'control', training, start: start('unpruned', 'S', 1, 1) })]
    const all = [big, small, tuned('mine'), tuned('other'), tuned('control')], found = fineTuned(big, all, runs)
    expect(found.map(t => [t.selector, t.control, t.keep, t.accuracy])).toEqual([['random', false, 1, 80], ['unpruned', true, 1, 80]])
    expect(found.map(t => tunedName(t, 'Random', found))).toEqual(['Random + 20 epochs', 'Trained directly + 20 epochs'])
    expect(tunedName(found[0], 'Random', [found[0], { ...found[1], rate: 0.001 }])).toBe('Random + 20 epochs, rate 0.0003')
    expect(fineTuned({ ...big, explore_rows: 5 }, all, runs)).toEqual([])
    expect(directBaselines(big, all).map(b => b.experiment)).toEqual(['small'])
  })
  test('the direct line joins the mean over seeds of each size, with this ensemble at its own size', () => {
    const whole = (id: string, size: number, accuracy: number) => pruned({ id, labels: [id], runs: [id], pool: Array(size).fill(pruned().pool[0]), results: [{ ...pruned().results[0], keep: size, explore: scores(accuracy) }] })
    const own = whole('own', 4, 72), all = [own, whole('a', 2, 70), whole('b', 2, 71), whole('c', 4, 73)]
    expect(directLine(own, all).line).toEqual([{ keep: 2, mean: 70.5 }, { keep: 4, mean: 72.5 }])
    expect(directLine(own, [own])).toEqual({ dots: [], line: [] })
    expect(directLine({ ...own, checkpoints: ['c', 'd'] }, all).line[1]).toEqual({ keep: 4, mean: 73 })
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
    expect(hardwareGroup(hardware({ run: 'long', accuracy: null }), data)).toBeNull()
  })
  test('each stage and kind has its own frontier', () => {
    const items = [hardware({ id: 'a', luts: 50, accuracy: 60 }), hardware({ id: 'b', luts: 60, accuracy: 55, architectures: ['neuralut', 'polylut'] }),
      hardware({ id: 'c', luts: 70, accuracy: 50, stage: 'placed_and_routed' }), hardware({ id: 'd', luts: 10, accuracy: 90, architectures: [] })]
    const ids = (split: Split) => frontiers(items, luts, split).map(l => [l.stage, l.key, l.line.map(h => h.id).join()])
    expect(ids('stage')).toEqual([['estimated', '', 'd'], ['placed_and_routed', '', 'c']])
    expect(ids('kind')).toEqual([['estimated', 'mixed', 'b'], ['estimated', 'same', 'a'], ['placed_and_routed', 'same', 'c']])
    expect(ids('architecture').map(x => x[1])).toEqual(['neuralut', 'neuralut+polylut', 'neuralut'])
  })
  test('one architecture is compared with mixed at equal cost, stage and direction', () => {
    const both = ['neuralut', 'polylut'], fmax = HARDWARE_METRICS.find(m => m.key === 'fmax_mhz')!
    const items = [hardware({ id: 's1', luts: 100, accuracy: 60, fmax_mhz: 900 }), hardware({ id: 's2', luts: 300, accuracy: 70, fmax_mhz: 500 }), hardware({ id: 'm', luts: 200, accuracy: 65, fmax_mhz: 700, architectures: both })]
    const rows = (l: Hardware[], m = luts) => sameAgainstMixed(l, m).map(r => [r.budget, r.same?.id, r.mixed?.id])
    expect(rows(items)).toEqual([[100, 's1', undefined], [200, 's1', 'm'], [300, 's2', 'm']])
    expect(rows(items, fmax)).toEqual([[500, 's2', 'm'], [700, 's1', 'm'], [900, 's1', undefined]])
    expect(rows([items[0], { ...items[2], stage: 'placed_and_routed' }])).toEqual([])   // an estimate is no rival for a measurement
  })
  test('a circuit must meet every budget, and unknown never does', () => {
    const fmax = HARDWARE_METRICS.find(m => m.key === 'fmax_mhz')!, h = hardware({ luts: 100, fmax_mhz: 500 })
    const ok = (a: number, b: number, x = h) => fits(x, [{ metric: luts, limit: a }, { metric: fmax, limit: b }])
    expect([ok(100, 500), ok(99, 500), ok(100, 501), ok(100, 500, hardware({ luts: 100 })), fits(h, [])]).toEqual([true, false, false, false, true])
  })
  test('only parts that make up the whole circuit may be stacked', () => {
    const parts = (components: Hardware['components'], total: number | null = 100) => addsUp(hardware({ luts: total, components }), 'luts')?.length ?? null
    expect(parts({ neurons: 90, combiner: 10, 'winner (not in total)': null })).toBe(2)
    expect([parts({ neurons: 90, combiner: 11 }), parts({ neurons: 90, combiner: null }), parts({}), parts({ neurons: 90, combiner: 10 }, null)]).toEqual([null, null, null, null])
  })
  test('a circuit listed twice counts once', () => {
    const items = [hardware({ id: 'run', circuit_key: 'a|0' }), hardware({ id: 'pruning', circuit_key: 'a|0' }), hardware({ id: 'tool', circuit_key: 'a|0', stage: 'synthesized' }), hardware({ id: 'x' }), hardware({ id: 'y' })]
    expect(eachOnce(items).map(h => h.id)).toEqual(['run', 'tool', 'x', 'y'])
  })
  test('an estimate is compared only with a tool result of the same circuit', () => {
    const items = [hardware({ id: 'poor', circuit_key: 'a|0' }), hardware({ id: 'rich', circuit_key: 'a|0', flip_flops: 5 }), hardware({ id: 'tool', circuit_key: 'a|0', stage: 'synthesized' }),
      hardware({ id: 'other', circuit_key: 'b|0', stage: 'synthesized' }), hardware({ id: 'nameless', stage: 'synthesized' }), hardware({ id: 'part', circuit_key: 'a|0', stage: 'synthesized', scope: 'component' })]
    expect(againstEstimate(items).map(p => [p.tool.id, p.estimate.id])).toEqual([['tool', 'rich']])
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
  const names = ['Accuracy', 'Greedy', 'Random', 'Exhaustive', 'Trained directly', 'Another method']
  const series = names.map(name => ({ name, color: '#7B61D9', symbol: 'circle', dots: [], hideDots: true, trend: [{ x: 1, y: 60, low: null, high: null }] }))
  const option = sizeChart({ series, sizes: [1, 2], x: 'Members kept', y: 'Accuracy (%)', format: v => `${v}%`, range: 'range' })
  const svg = chartSvg(option, 360, 260, 'smoke test, not a result')
  for (const word of [...names, 'Members kept (smoke test, not a result)']) expect(svg).toContain(word)
  expect(chartSvg(option, 360, 260)).not.toContain('smoke')
})

describe('ensembles', () => {
  test('a choice belongs to an analysis only if the checkpoints are the same, in the same order', () => {
    const a = analysis({ checkpoints: ['c', 'd'] })
    const same = (checkpoints: string[], over = {}) => sameMembers(pruned({ checkpoints, ...over }), a)
    expect([same(['c', 'd']), same(['d', 'c']), same(['c']), same(['c', 'd'], { withheld: true }), same(['c', 'd'], { smoke: true })]).toEqual([true, false, false, false, false])
  })
  test('the path goes from everyone to one and uses one random seed', () => {
    expect(selectionPath(pruned(), 'random').map(r => [r.keep, r.members, r.seed])).toEqual([[2, [0, 1], null], [1, [1], 0]])
  })
  test('unknown costs give no saving, and zero is a value', () => {
    expect([retention(35, 70), retention(null, 70), retention(35, undefined)]).toEqual([50, null, null])
    expect([saving(25, 100), saving(0, 100), saving(null, 100), saving(5, null)]).toEqual([75, 100, null, null])
  })
  test('correlations have a real minus sign, and none before zero', () => {
    expect([correlation(-0.261), correlation(-0.001), correlation(1), correlation(0.65, true), correlation(-0.04, true), correlation(-0.001, true)]).toEqual(['−0.26', '0.00', '1.00', '.65', '−.04', '0'])
  })
})

describe('colour tables', () => {
  test('every number can be read on its colour', () => {
    const light = (hex: string) => [1, 3, 5].map(i => parseInt(hex.slice(i, i + 2), 16) / 255).map(v => (v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)).reduce((a, v, i) => a + v * [0.2126, 0.7152, 0.0722][i], 0)
    for (const colors of [AMOUNT, SIGNED]) for (let i = 0; i <= 100; i++) {
      const fill = shade(colors, i / 100), a = light(fill), b = light(inkOn(fill))
      expect((Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05)).toBeGreaterThanOrEqual(4.5)
    }
  })
  test('ends of the scale are the end colours, and values beyond it stay there', () => {
    expect([shade(AMOUNT, 0), shade(AMOUNT, 1), shade(AMOUNT, 7)].map(s => s.toUpperCase())).toEqual([AMOUNT[0], AMOUNT[3], AMOUNT[3]])
  })
  test('an exported table shows its numbers, a dash for unknown and nothing for a member beside itself', () => {
    const svg = chartSvg(heatChart({ rows: ['#0', '#1', '#2'], columns: ['#0', '#1', '#2'], values: [[null, 41.5, null], [41.5, null, 7], [null, 7, null]], x: 'Member', y: 'Member', colors: AMOUNT, low: 0, high: 100, short: v => v.toFixed(1), tip: () => ({ title: '', value: '', label: '' }) }), 400, 300)
    expect(svg.match(/>41\.5</g)).toHaveLength(2)
    expect(svg.match(/>–</g)).toHaveLength(2)
  })
  test('exported bars name the groups, the line and the values', () => {
    const svg = chartSvg(barChart({ names: ['#0', '#1'], groups: [{ name: 'NeuraLUT', color: '#7B61D9', values: [44.6, null] }, { name: 'PolyLUT', color: '#E0692B', values: [null, 50.2] }], x: 'Member', y: 'Accuracy alone (%)', format: v => `${v}%`, reference: { y: 70.8, label: 'all together 70.8%' } }), 500, 300)
    for (const word of ['NeuraLUT', 'PolyLUT', '44.6', '50.2', 'all together 70.8%']) expect(svg).toContain(word)
  })
})

describe('planner', () => {
  const draft: Draft = { name: 'Awkward text!', question: 'Is it: yes or no? # "really"', hypothesis: "- it's\n  two lines: é", decision: '', configs: ['configs/neuralut/xs.yml', 'configs/logicnets/s.yml'], members: '1, 4,4 8', seeds: '1101 1102', epochs: '100', layout: 'hybrid', smoke: false }
  test('the file is the one that the Python tests read back', () => {
    expect(planYaml(draft)).toBe(readFileSync('../tests/draft.yml', 'utf8'))
  })
  test('numbers are whole, positive and counted once', () => {
    expect([numbers('1, 4,4 8'), numbers('0'), numbers('-1'), numbers('1.5'), numbers('1e3'), numbers('')]).toEqual([[1, 4, 8], null, null, null, null, null])
  })
  test('an incomplete draft says what is missing', () => {
    expect(faults(draft)).toEqual([])
    expect(faults({ ...draft, name: '..', configs: [], members: 'x', epochs: '' })).toHaveLength(4)
    expect(faults({ ...draft, epochs: '', smoke: true })).toEqual([])
    expect(planYaml({ ...draft, epochs: '', smoke: true })).not.toContain('epochs')
    expect(fileName('../../etc/passwd')).toBe('etc-passwd')
  })
  test('runs in other folders are neither done nor missing', () => {
    const items = [planned(), planned({ elsewhere: 'complete' }), planned({ status: 'complete' }), planned({ status: 'failed' })]
    expect(items.map(isMissing)).toEqual([true, false, false, false])
    expect(progress(plan(items))).toEqual({ total: 4, done: 1, missing: 1, elsewhere: 1, started: 1 })
  })
})
