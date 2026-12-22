import { cleanup, render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter } from 'react-router-dom'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import { App } from '../src/App'
import type { Index } from '../src/lib/types'
import { hardware, index, run } from './make'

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

const PAGES: [string, string][] = [['/', 'Overview'], ['/experiments', 'Experiments'], ['/models', 'Model comparison'], ['/pruning', 'Pruning'], ['/aggregation', 'Aggregation'], ['/hardware', 'Hardware'], ['/reports', 'Reports']]
test.each(PAGES)('%s opens with no artifacts at all', async (path, title) => {
  open(path, index())
  expect(await screen.findByRole('heading', { level: 1, name: title })).toBeTruthy()
})
test.each(PAGES)('%s opens with one half-finished run and only reads', async (path, title) => {
  open(path, index({ runs: [run({ status: 'running', best: null, seconds: null, seconds_per_epoch: null, parameters: null, epochs_done: 0 })] }))
  expect(await screen.findByRole('heading', { level: 1, name: title })).toBeTruthy()
  expect(requests.every(([url, init]) => url.startsWith('/api/') && (init?.method ?? 'GET') === 'GET')).toBe(true)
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
  expect(within(row).getAllByText('–')).toHaveLength(6)
  expect(within(row).queryByText('0')).toBeNull()
})

test('a run page says what was not recorded', async () => {
  open('/experiments/a~b~x-1', index({ runs: [run()] }))
  expect(await screen.findByText(/Not evaluated/)).toBeTruthy()
  expect(screen.getByText('Best validation accuracy')).toBeTruthy()
})
