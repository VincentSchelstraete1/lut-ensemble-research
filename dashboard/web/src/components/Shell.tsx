import { ArrowLeftRight, ClipboardList, Combine, Cpu, FileChartColumn, FlaskConical, LayoutGrid, ListTree, Scissors, Waypoints } from 'lucide-react'
import { NavLink, Outlet } from 'react-router-dom'
import { useLab } from '../lib/data'
import { ago } from '../lib/format'

const PAGES = [
  { to: '/', label: 'Overview', icon: LayoutGrid },
  { to: '/experiments', label: 'Experiments', icon: ListTree },
  { to: '/planner', label: 'Planner', icon: ClipboardList },
  { to: '/models', label: 'Model comparison', icon: ArrowLeftRight },
  { to: '/ensembles', label: 'Ensemble explorer', icon: Waypoints },
  { to: '/pruning', label: 'Pruning', icon: Scissors },
  { to: '/aggregation', label: 'Aggregation', icon: Combine },
  { to: '/hardware', label: 'Hardware', icon: Cpu },
  { to: '/reports', label: 'Reports', icon: FileChartColumn },
]

export function Shell() {
  const { index, error, at, smoke, setSmoke, hiddenSmoke } = useLab()
  const missing = index.sources.filter(s => !s.exists)
  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <span className="brand-mark" aria-hidden><i /><i /><i /><i className="open" /></span>
          <span>LUT Ensemble<br />Lab</span>
        </div>
        <nav aria-label="Pages">
          {PAGES.map(p => <NavLink key={p.to} to={p.to} end={p.to === '/'} title={p.label}><p.icon size={18} aria-hidden /><span>{p.label}</span></NavLink>)}
        </nav>
        <div className="sidebar-foot">
          <label className="switch" title="Smoke runs use 2,048 training rows. They test the pipeline only.">
            <input type="checkbox" checked={smoke} onChange={e => setSmoke(e.target.checked)} />
            <i aria-hidden /><span>Smoke tests<small>{hiddenSmoke} runs</small></span>
          </label>
          <p className={`connection ${error ? 'bad' : ''}`} role="status">
            <i aria-hidden />
            {error ? <span>Connection lost<small>Showing data from {at ? ago(at) : 'earlier'}</small></span>
              : <span>Read-only<small>{index.sources.length === 1 ? '1 runs folder' : `${index.sources.length} runs folders`}</small></span>}
          </p>
        </div>
      </aside>
      <main>
        {smoke && <p className="banner"><FlaskConical size={15} aria-hidden />Smoke tests are shown. They use 2,048 training rows, so their accuracies mean nothing.</p>}
        {missing.map(s => <p key={s.name} className="banner banner-warn">Folder not found: {s.path}</p>)}
        <Outlet />
        {index.problems.length > 0 && (
          <details className="problems"><summary>{index.problems.length} file(s) could not be shown</summary>
            <ul>{index.problems.map(p => <li key={p.file}><code>{p.file}</code> {p.message}</li>)}</ul></details>
        )}
      </main>
    </div>
  )
}
