import { cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { App } from '../src/App'
import type { Index } from '../src/lib/types'
import { analysis, hardware, index, plan, planned, pruned, run } from './make'

// Charts need a real layout engine. Their options are tested apart, and the pages are tested by their text and tables.
vi.mock('../src/lib/echarts', () => ({ createChart: () => ({ setOption() {}, resize() {}, dispose() {}, on() {}, off() {} }), chartSvg: () => '' }))

const requests: [string, RequestInit | undefined][] = []
function open(path: string, data: Index) {
  vi.stubGlobal('ResizeObserver', class { observe() {} unobserve() {} disconnect() {} })
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    requests.push([url, init])
    return { ok: true, status: 200, text: async () => JSON.stringify(url.startsWith('/api/index') ? data : {}) }
  })
  return render(<MemoryRouter initialEntries={[path]}><App /></MemoryRouter>)
}
beforeEach(() => { localStorage.clear(); requests.length = 0 })
afterEach(() => { cleanup(); vi.unstubAllGlobals() })

const PAGES: [string, string][] = [['/', 'Overview'], ['/experiments', 'Experiments'], ['/planner', 'Planner'], ['/ensembles', 'Ensemble explorer'], ['/models', 'Model comparison'], ['/pruning', 'Pruning'], ['/aggregation', 'Aggregation'], ['/hardware', 'Hardware'], ['/reports', 'Reports']]
test.each(PAGES)('%s opens with no artifacts at all', async (path, title) => {
  open(path, index())
  expect(await screen.findByRole('heading', { level: 1, name: title })).toBeTruthy()
})
test.each(PAGES)('%s opens with one half-finished run and only reads', async (path, title) => {
  open(path, index({ runs: [run({ status: 'running', best: null, seconds: null, seconds_per_epoch: null, parameters: null, epochs_done: 0 })] }))
  expect(await screen.findByRole('heading', { level: 1, name: title })).toBeTruthy()
  expect(requests.every(([url, init]) => url.startsWith('/api/') && (init?.method ?? 'GET') === 'GET')).toBe(true)
})

const untouched = (id: string) => pruned({ id, folder: id, updated_at: 2000, explored: false, seed_group: undefined, results: pruned().results.slice(0, 1).map(r => ({ ...r, explore: null })) })
test.each(PAGES)('%s opens when the newest selection only scored a whole ensemble', async (path, title) => {
  open(path, index({ pruning: [untouched('whole'), pruned({ explored: false, seed_group: undefined })] }))
  expect(await screen.findByRole('heading', { level: 1, name: title })).toBeTruthy()
})
test('experiments in folders of the same name can be told apart', async () => {
  open('/pruning', index({ pruning: ['first', 'second'].map(f => pruned({ id: `a~${f}~xs16-1101`, folder: 'xs16-1101' })) }))
  const names = within(await screen.findByLabelText('Experiment')).getAllByRole('option').map(o => o.textContent)
  expect(names).toEqual(['NeuraLUT-XS-n2-s1101, first/xs16-1101', 'NeuraLUT-XS-n2-s1101, second/xs16-1101'])
})
test('pruning lists only experiments that removed members', async () => {
  open('/pruning?experiment=whole', index({ pruning: [untouched('whole'), pruned()] }))
  const list = await screen.findByLabelText('Experiment')
  expect(within(list).getAllByRole('option')).toHaveLength(1)
  expect(screen.getByText(/removed no members/)).toBeTruthy()
})

test('smoke tests stay hidden until asked for, and are then marked', async () => {
  open('/experiments', index({ runs: [run(), run({ id: 'smoke', model: 'PolyLUT-XS', architectures: ['polylut'], smoke: true, cohort: 's' })] }))
  const table = await screen.findByRole('table', { name: 'Training runs' })
  expect(within(table).queryByText('PolyLUT-XS')).toBeNull()
  await userEvent.click(screen.getByRole('checkbox', { name: /Smoke tests/ }))
  const row = within(screen.getByRole('table', { name: 'Training runs' })).getByText('PolyLUT-XS').closest('tr')!
  expect(within(row).getByText('Smoke')).toBeTruthy()
})

test('filters narrow the table and can be cleared', async () => {
  open('/experiments', index({ runs: [run(), run({ id: 'two', model: 'LogicNet-S', architectures: ['logicnets'], seed: 1102 })] }))
  await userEvent.selectOptions(await screen.findByLabelText('Architecture'), 'logicnets')
  const table = () => within(screen.getByRole('table', { name: 'Training runs' }))
  expect(table().queryByText('NeuraLUT-XS')).toBeNull()
  await userEvent.click(screen.getByRole('button', { name: /Clear/ }))
  expect(table().getByText('NeuraLUT-XS')).toBeTruthy()
})

test('a missing measurement is a dash, never zero', async () => {
  open('/hardware', index({ hardware: [hardware({ label: 'ours' })] }))
  const row = (await screen.findByText('ours')).closest('tr')!
  expect(within(row).getByText('100')).toBeTruthy()
  expect(within(row).getAllByText('–')).toHaveLength(7)
  expect(within(row).queryByText('0')).toBeNull()
})

test('the hardware page keeps parts, complete circuits and budgets apart', async () => {
  const whole = { circuit_key: 'c|0,1', components: { neurons: 90, combiner: 10 }, component_flip_flops: { combiner: 4 }, member_costs: [{ position: 1, architecture: 'neuralut', luts: 45, flip_flops: null }], flip_flops: 30 }
  open('/hardware', index({ hardware: [hardware({ id: 'x', label: 'cheap', accuracy: 60, luts: 50 }), hardware({ id: 'y', label: 'full', ...whole }), hardware({ id: 'z', label: 'routed', origin: 'reference', stage: 'placed_and_routed', circuit_key: 'c|0,1', luts: 80, accuracy: null })] }))
  const facts = within(await screen.findByRole('region', { name: 'Complete circuit' })), parts = within(screen.getByRole('region', { name: 'Parts' }))
  expect(facts.getByText('100')).toBeTruthy()
  expect(facts.queryByText('Combiner')).toBeNull()
  expect(within(parts.getByText('Combiner').closest('tr')!).getByText('10')).toBeTruthy()
  expect(within(parts.getByText('#1').closest('tr')!).getByText('–')).toBeTruthy()
  expect(within(screen.getByRole('table', { name: 'Estimates against Vivado' })).getByText('+25.0%')).toBeTruthy()
  expect(screen.getByText('This group does not have both kinds yet')).toBeTruthy()
  const candidates = () => within(screen.getByRole('table', { name: 'Hardware candidates' }))
  await userEvent.type(screen.getByLabelText('LUTs, at most'), '60')
  expect([candidates().queryByText('full'), !!candidates().getByText('cheap')]).toEqual([null, true])
  await userEvent.type(screen.getByLabelText('Flip-flops, at most'), '99')   // the cheap one does not know its registers
  expect(candidates().queryByText('cheap')).toBeNull()
  await userEvent.click(screen.getByRole('button', { name: 'Clear budgets' }))
  expect(candidates().getByText('full')).toBeTruthy()
})

test('a run page says what was not recorded', async () => {
  open('/experiments/a~b~x-1', index({ runs: [run()] }))
  expect(await screen.findByText(/Not evaluated/)).toBeTruthy()
  expect(screen.getByText('Best validation accuracy')).toBeTruthy()
})

test('the explorer shows members, pairs and the saved choices of the same checkpoints only', async () => {
  open('/ensembles', index({ analyses: [analysis()], pruning: [pruned({ id: 'other', checkpoints: ['d'], folder: 'other' }), pruned()] }))
  const members = within(await screen.findByRole('table', { name: 'Member contribution' }))
  expect(members.getAllByText('56.00%')).toHaveLength(2)
  expect(members.getAllByText('+0.0500')).toHaveLength(2)
  const path = within(screen.getByRole('table', { name: 'Members kept at each size' }))
  expect(path.getAllByRole('row')).toHaveLength(3)   // the heading, both members, one member
  expect(path.getAllByLabelText('removed')).toHaveLength(1)
  expect(screen.getByRole('link', { name: 'Open in Pruning' }).getAttribute('href')).toContain('a~e')
  // The pair table leaves unknown values open.
  await userEvent.click(screen.getByRole('button', { name: 'Error correlation' }))
  await userEvent.click(within(screen.getByText('Correlation of errors').closest('figure')!).getByRole('button', { name: 'Show as table' }))
  expect(within(screen.getByText('Correlation of errors').closest('figure')!).getAllByText('–')).toHaveLength(4)
})

test('a link to something that is not there says so', async () => {
  open('/ensembles?analysis=gone', index({ analyses: [analysis()] }))
  expect(await screen.findByText(/was not found/)).toBeTruthy()
})

test('pruning shows accuracy kept, LUTs saved and the reading of the seed comparison', async () => {
  const c = { group: 'G', method: 'greedy', keep: 1, against: 'random', n: 3, mean: 6, sd: 1, low: 3.5, high: 8.5, seeds: [1, 2, 3], wins: 3, p: 0.25, smallest_p: 0.25, effect: 4, p_adjusted: 0.25, reading: 'exploratory' }
  open('/pruning', index({ pruning: [pruned()], seeds: { pruning: { summaries: [], comparisons: [c, { ...c, group: 'another ensemble', mean: 99 }] }, sizes: {} } }))
  const row = within((await screen.findByText('Greedy, keep 1')).closest('tr')!)
  expect(row.getByText('90.00%')).toBeTruthy()
  expect(row.getByText('75.00%')).toBeTruthy()
  const random = within(screen.getByText('Random, keep 1 (mean of 2)').closest('tr')!)
  expect(random.getAllByText('–')).toHaveLength(2)   // unknown LUTs do not become a saving
  const seeds = within(screen.getByRole('table', { name: 'Comparisons across training seeds' }))
  expect(seeds.getByText('Exploratory')).toBeTruthy()
  expect(seeds.getByText('Greedy − random choice')).toBeTruthy()
  expect(seeds.queryByText('+99.00')).toBeNull()
})

test('the planner lists what is missing and only hands over commands', async () => {
  const items = [planned({ name: 'done', status: 'complete', run: 'r', commit: 'abcdef0123', dirty: true, steps: { analyzed: false, selected: false, explored: false }, next: 'lutens analyze r' }), planned({ name: 'other', elsewhere: 'running', run: 'q' }), planned({ name: 'open' })]
  open('/planner', index({ planner: [plan(items, { hypothesis: 'It helps' })] }))
  expect(await screen.findByText('1 of 3 runs')).toBeTruthy()
  expect(screen.getByText('It helps')).toBeTruthy()
  expect(screen.getAllByText('Not written in the plan')).toHaveLength(2)
  const table = () => within(screen.getByRole('table', { name: 'Planned runs' }))
  expect(within(table().getByText('done').closest('tr')!).getByText(/uncommitted changes/)).toBeTruthy()
  expect(within(table().getByText('other').closest('tr')!).queryByText(/lutens train/)).toBeNull()
  await userEvent.click(screen.getByRole('button', { name: 'Missing 1' }))
  expect(table().getAllByRole('row')).toHaveLength(2)
  const user = userEvent.setup()   // with a clipboard
  await user.click(table().getByRole('button', { name: /^Copy: lutens train/ }))
  expect(await navigator.clipboard.readText()).toBe('lutens train --config a.yml --out runs/x')
  expect(requests.every(([url, init]) => url.startsWith('/api/') && (init?.method ?? 'GET') === 'GET')).toBe(true)
})

test('a new plan appears once nothing is missing', async () => {
  open('/planner?plan=new', index({ baselines: [{ name: 'NeuraLUT-XS', architecture: 'neuralut', file: 'configs/neuralut/xs.yml' }], budget: { epochs: 100, rule: null, file: 'x' } }))
  expect(await screen.findByText('Pick at least one model.')).toBeTruthy()
  await userEvent.type(screen.getByLabelText('Name'), 'My plan')
  await userEvent.click(screen.getByLabelText('NeuraLUT-XS'))
  expect(screen.getByLabelText('Plan file', { selector: 'pre' }).textContent).toContain('out: runs/my-plan\nconfigs: [configs/neuralut/xs.yml]')
  expect(screen.getByText('12 runs')).toBeTruthy()
})
