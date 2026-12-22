import { Link, Route, Routes } from 'react-router-dom'
import { Shell } from './components/Shell'
import { Empty, Page } from './components/ui'
import { LabProvider } from './lib/data'
import { Aggregation } from './pages/Aggregation'
import { Ensembles } from './pages/Ensembles'
import { Experiment } from './pages/Experiment'
import { Experiments } from './pages/Experiments'
import { HardwarePage } from './pages/Hardware'
import { Models } from './pages/Models'
import { Overview } from './pages/Overview'
import { Planner } from './pages/Planner'
import { Pruning } from './pages/Pruning'
import { Reports } from './pages/Reports'

const waiting = (error: string | null) => (
  <div className="waiting">{error
    ? <Empty title="The dashboard server does not answer"><p>Start it with <code>python3 -m dashboard</code>. This page retries by itself.</p><p className="note">{error}</p></Empty>
    : <p>Reading experiment files…</p>}</div>
)

export function App() {
  return (
    <LabProvider waiting={waiting}>
      <Routes>
        <Route element={<Shell />}>
          <Route index element={<Overview />} />
          <Route path="experiments" element={<Experiments />} />
          <Route path="experiments/:id" element={<Experiment />} />
          <Route path="models" element={<Models />} />
          <Route path="planner" element={<Planner />} />
          <Route path="ensembles" element={<Ensembles />} />
          <Route path="pruning" element={<Pruning />} />
          <Route path="aggregation" element={<Aggregation />} />
          <Route path="hardware" element={<HardwarePage />} />
          <Route path="reports" element={<Reports />} />
          <Route path="*" element={<Page title="Page not found"><Link to="/">Go to the overview</Link></Page>} />
        </Route>
      </Routes>
    </LabProvider>
  )
}
