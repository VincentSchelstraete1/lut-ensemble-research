import { Search, X } from 'lucide-react'
import { useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import { DataTable, type Column } from '../components/DataTable'
import { LearningCurves } from '../components/figures'
import { Empty, ModelName, Page, Panel, Progress, Select, StatusPill } from '../components/ui'
import { filterRuns, modelNames, NO_FILTERS, options, readable, type Filters } from '../lib/analysis'
import { useCurves, useLab } from '../lib/data'
import { ago, decimal, duration, percent } from '../lib/format'
import { architecture } from '../lib/registry'
import type { Run } from '../lib/types'

const MOST = 4   // more lines in one chart cannot be told apart

export function Experiments() {
  const { index, runs, smoke, hiddenSmoke } = useLab()
  const [params, setParams] = useSearchParams(), navigate = useNavigate()
  const [picked, setPicked] = useState<string[]>([])
  const f = Object.fromEntries(Object.keys(NO_FILTERS).map(k => [k, params.get(k) ?? ''])) as unknown as Filters
  const set = (key: keyof Filters) => (value: string) => setParams(p => { if (value) p.set(key, value); else p.delete(key); return p }, { replace: true })
  const shown = filterRuns(runs, f), names = modelNames(runs), filtered = Object.values(f).some(Boolean)
  const compared = picked.map(id => runs.find(r => r.id === id)).filter(r => r !== undefined)
  const { curves } = useCurves(compared)
  const mixed = new Set(compared.map(r => r.cohort)).size > 1
  const pick = (id: string) => setPicked(p => (p.includes(id) ? p.filter(x => x !== id) : p.length < MOST ? [...p, id] : p))
  const choices = (key: keyof Filters, get: (r: Run) => string | number | null, show = (v: string) => v) =>
    ({ value: f[key], onChange: set(key), options: options(runs, get).map(v => ({ value: v, label: show(v) })) })

  const columns: Column<Run>[] = [
    { key: 'pick', label: '', cell: r => <input type="checkbox" aria-label={`Compare ${r.id}`} checked={picked.includes(r.id)} disabled={!picked.includes(r.id) && picked.length >= MOST} onChange={() => pick(r.id)} /> },
    { key: 'model', label: 'Model', sort: r => `${r.model} ${String(r.members).padStart(4, '0')}`, cell: r => <ModelName run={r} name={names.get(r.variant)} /> },
    { key: 'seed', label: 'Seed', sort: r => r.seed, cell: r => r.seed },
    { key: 'status', label: 'Status', sort: r => r.status, cell: r => r.status === 'complete' ? <StatusPill status={r.status} /> : <span className="progress-cell"><StatusPill status={r.status} /><Progress value={r.epochs_done} total={r.epochs_planned ?? 0} label={`${r.epochs_done} of ${r.epochs_planned} epochs`} /></span> },
    { key: 'epochs', label: 'Epochs', number: true, sort: r => r.epochs_planned, cell: r => (r.epochs_done === r.epochs_planned ? r.epochs_done : `${r.epochs_done} / ${r.epochs_planned}`) },
    { key: 'accuracy', label: 'Validation accuracy', number: true, sort: r => r.best?.accuracy ?? null, cell: r => <>{percent(r.best?.accuracy)}{r.best && !r.best.final && <small> so far</small>}</> },
    { key: 'loss', label: 'Validation loss', number: true, sort: r => r.best?.loss ?? null, cell: r => decimal(r.best?.loss, 4) },
    { key: 'time', label: 'Runtime', number: true, sort: r => r.seconds, cell: r => duration(r.seconds) },
    { key: 'data', label: 'Data split', sort: r => r.protocol ?? '', cell: r => <span className="nowrap">{r.protocol ?? '–'}</span> },
    { key: 'updated', label: 'Updated', number: true, sort: r => r.updated_at, cell: r => ago(r.updated_at) },
  ]
  return (
    <Page title="Experiments" lead={`${shown.length} of ${runs.length} training runs. Tick up to ${MOST} to compare their curves.`}>
      <div className="filters">
        <label className="search"><Search size={16} aria-hidden /><input type="search" aria-label="Search runs" placeholder="Search model, seed, folder" value={f.q} onChange={e => set('q')(e.target.value)} /></label>
        <Select label="Architecture" all="All" {...choices('architecture', r => r.architectures[0], v => architecture(v).label)} />
        <Select label="Ensemble size" all="All" {...choices('members', r => r.members)} />
        <Select label="Seed" all="All" {...choices('seed', r => r.seed)} />
        <Select label="Budget" all="All" {...choices('epochs', r => r.epochs_planned, v => `${v} epochs`)} />
        <Select label="Status" all="All" {...choices('status', r => r.status)} />
        {index.sources.length > 1 && <Select label="Folder" all="All" {...choices('source', r => r.source)} />}
        {filtered && <button type="button" className="button quiet" onClick={() => setParams({}, { replace: true })}><X size={15} aria-hidden />Clear</button>}
      </div>
      {compared.length > 0 && (
        <div className="bento">
          <div className="panel span-6"><LearningCurves runs={compared} curves={curves} field="val_accuracy" by="run" height={260} note={mixed ? 'These runs used different data or budgets, so compare shapes, not values.' : 'Validation rows'} /></div>
          <div className="panel span-6"><LearningCurves runs={compared} curves={curves} field="val_loss" by="run" height={260} note={<button type="button" onClick={() => setPicked([])} style={{ textDecoration: 'underline' }}>Clear selection</button>} /></div>
        </div>
      )}
      <Panel>
        {shown.length ? <DataTable label="Training runs" columns={columns} items={shown} id={r => r.id} initial={{ key: 'updated', descending: true }} onOpen={r => navigate(`/experiments/${encodeURIComponent(r.id)}`)} />
          : <Empty title={filtered ? 'No run matches these filters' : 'No full-length runs yet'}>{!smoke && hiddenSmoke > 0 && <p>{hiddenSmoke} smoke tests are hidden. The sidebar switch shows them.</p>}</Empty>}
      </Panel>
      {index.runs.length > readable(index).length && (
        <Panel title="Could not be read" note="A record may be half-written. The page tries again by itself."><ul style={{ paddingLeft: 18 }}>{index.runs.filter(r => r.status === 'unreadable').map(r => <li key={r.id}><code>{r.path}</code> {r.problems.join(' ')}</li>)}</ul></Panel>
      )}
    </Page>
  )
}
