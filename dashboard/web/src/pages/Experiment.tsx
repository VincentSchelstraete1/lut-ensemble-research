import { ArrowLeft } from 'lucide-react'
import { Link, useParams } from 'react-router-dom'
import { RunCurve } from '../components/figures'
import { DataFacts, ModelFacts, ProvenanceFacts, TrainingFacts } from '../components/RunRecord'
import { Empty, Glyph, Page, Panel, SmokeTag, StatusPill, Tile } from '../components/ui'
import { readable } from '../lib/analysis'
import { useCurves, useLab } from '../lib/data'
import { ago, bytes, count, dateTime, decimal, duration, members, percent } from '../lib/format'
import { architectureOf } from '../lib/registry'

export function Experiment() {
  const { id } = useParams(), { index } = useLab()
  const run = readable(index).find(r => r.id === id)
  const { curves, error } = useCurves(run ? [run] : [])
  const back = <Link to="/experiments" className="crumb"><ArrowLeft size={14} aria-hidden style={{ verticalAlign: -2 }} /> Experiments</Link>
  if (!run) return <Page title="Run not found">{back}<p>Its folder may have been moved or renamed.</p></Page>
  const epochs = curves?.[run.id] ?? [], live = run.status === 'running', b = run.best
  const pruning = index.pruning.filter(p => p.runs?.includes(run.id)), hardware = index.hardware.filter(h => h.run === run.id)
  return (
    <div className="page">
      <header>
        {back}
        <div className="run-title" style={{ marginTop: 10 }}>
          <Glyph total={run.members} color={architectureOf(run).color} size="large" />
          <div><h1>{run.model}, {members(run.members)}</h1><p className="note">Seed {run.seed}, {run.epochs_planned} epochs, updated {ago(run.updated_at)}</p></div>
          <StatusPill status={run.status} />{run.smoke && <SmokeTag />}
        </div>
      </header>
      {run.problems.map(p => <p key={p} className="banner banner-warn">{p}</p>)}
      <div className="bento">
        <Tile tint="lavender" label={live ? 'Best so far, validation' : 'Best validation accuracy'} value={percent(b?.accuracy)} detail={b ? `Epoch ${b.epoch}, on ${count(b.rows)} rows` : 'No epoch finished'} />
        <Tile tint="sage" label="Validation loss" value={decimal(b?.loss, 4)} detail="At the same epoch" />
        <Tile tint="peach" label="Training time" value={duration(run.seconds)} detail={live && run.eta_seconds !== null ? `About ${duration(run.eta_seconds)} left` : `${duration(run.seconds_per_epoch)} per epoch`} />
        <Tile tint="sky" label="Epochs" value={`${run.epochs_done} of ${run.epochs_planned}`} detail={`${count(run.parameters)} trainable parameters`} />
        {epochs.length ? <>
          <div className="panel span-6"><RunCurve run={run} epochs={epochs} kind="accuracy" note="Training accuracy is not recorded by the trainers, so it is not shown." /></div>
          <div className="panel span-6"><RunCurve run={run} epochs={epochs} kind="loss" note="Training loss is averaged during the epoch, validation loss is measured after it." /></div>
          <div className="panel span-6"><RunCurve run={run} epochs={epochs} kind="lr" height={220} /></div>
        </> : <Panel span={6}><Empty title={error ? 'The curves could not be read' : curves ? 'The first epoch has not finished' : 'Reading curves…'}>{error && <p>{error}</p>}</Empty></Panel>}
        <Panel title="Checkpoints and results" span={6}>
          <div className="table-wrap"><table aria-label="Checkpoints"><tbody>
            {run.checkpoints.map(c => <tr key={c.name}><td><code>{c.name}</code></td><td className="num">{bytes(c.bytes)}</td></tr>)}
            {!run.checkpoints.length && <tr><td>No checkpoint saved yet</td></tr>}
            {pruning.map(p => <tr key={p.id}><td><Link to={`/pruning?experiment=${encodeURIComponent(p.id)}`}>Pruning: {p.folder}</Link></td><td className="num">{p.explored ? 'explored' : 'selected'}</td></tr>)}
            {hardware.map(h => <tr key={h.id}><td><Link to="/hardware">Hardware, {h.stage.replaceAll('_', ' ')}</Link></td><td className="num">{count(h.luts)} LUTs</td></tr>)}
          </tbody></table></div>
          <p className="note" style={{ marginTop: 'auto', paddingTop: 12 }}>Last log entry {dateTime(run.updated_at)}</p>
        </Panel>
        <Panel title="Model" span={6}><ModelFacts run={run} /></Panel>
        <Panel title="Training" span={6}><TrainingFacts run={run} /></Panel>
        <Panel title="Data" span={6}><DataFacts run={run} /></Panel>
        <Panel title="Provenance" span={6}><ProvenanceFacts run={run} /></Panel>
      </div>
    </div>
  )
}
