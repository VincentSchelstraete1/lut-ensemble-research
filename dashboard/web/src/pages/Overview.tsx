import { Check } from 'lucide-react'
import { Fragment, useMemo } from 'react'
import { Link } from 'react-router-dom'
import { Chart, Figure } from '../components/Figure'
import { Empty, Glyph, ModelName, Page, Panel, Progress, RoleTag, StatusPill, Tile } from '../components/ui'
import { cohorts, independent, sortBy } from '../lib/analysis'
import { lineChart } from '../lib/charts'
import { useCurves, useLab } from '../lib/data'
import { ago, decimal, duration, members, percent } from '../lib/format'
import { architecture, ARCHITECTURES, architectureOf } from '../lib/registry'
import type { Plan, Run } from '../lib/types'

const link = (r: { id: string }) => `/experiments/${encodeURIComponent(r.id)}`

function Live({ runs }: { runs: Run[] }) {
  const active = sortBy(runs.filter(r => r.status === 'running'), r => r.updated_at, true)
  const run = active[0] ?? sortBy(runs.filter(r => r.status === 'complete'), r => r.updated_at, true)[0]
  const { curves } = useCurves(run ? [run] : [])
  const epochs = run ? curves?.[run.id] : undefined
  const option = useMemo(() => {
    const o = lineChart({
      lines: [{ name: 'Validation accuracy', color: '#C9BAFA', wash: true, points: (epochs ?? []).map(e => [e.epoch, e.val_accuracy]) }],
      x: 'Epoch', y: '', format: v => `${Number(v.toFixed(1))}%`,
    }) as Record<string, any>
    const light = { color: '#BFB8D6' }
    Object.assign(o.xAxis, { max: run?.epochs_planned ?? undefined, min: 1, nameTextStyle: light, axisLabel: light, axisLine: { lineStyle: { color: '#5A5378' } } })
    Object.assign(o.yAxis, { axisLabel: { ...o.yAxis.axisLabel, ...light }, splitLine: { lineStyle: { color: '#3B3557' } } })
    return o
  }, [epochs, run?.epochs_planned])
  if (!run) return <section className="panel live span-7"><h2>Training</h2><p className="note">No runs found yet.</p></section>
  const live = run.status === 'running'
  return (
    <section className="panel live span-7" aria-label={live ? 'Training now' : 'Last finished run'}>
      <div className="live-top">
        <div>
          <StatusPill status={run.status} />
          <p className="live-title"><Glyph total={run.members} color="#C9BAFA" />{run.model}</p>
          <small>{members(run.members)}, seed {run.seed}{active.length > 1 && `, and ${active.length - 1} more training`}</small>
        </div>
        <p className="live-epoch"><b>{run.epochs_done}</b>of {run.epochs_planned} epochs</p>
      </div>
      {live && <Progress value={run.epochs_done} total={run.epochs_planned ?? 0} color="#C9BAFA" label="Epochs finished" />}
      <div className="live-facts">
        <span><small>{live ? 'Best so far' : 'Best validation accuracy'}</small><b>{percent(run.best?.accuracy)}</b></span>
        <span><small>{live ? 'Time left' : 'Training time'}</small><b>{live ? (run.eta_seconds === null ? '–' : `about ${duration(run.eta_seconds)}`) : duration(run.seconds)}</b></span>
        <span><small>Speed</small><b>{run.seconds_per_epoch === null ? '–' : `${duration(run.seconds_per_epoch)} per epoch`}</b></span>
        <span><small>{live ? 'Last update' : 'Finished'}</small><b>{ago(run.updated_at)}</b></span>
      </div>
      <div className="live-chart">{epochs?.length ? <Chart option={option} height={176} label="Validation accuracy per epoch" /> : <p className="note">The first epoch has not finished.</p>}</div>
      <Link to={link(run)}>Open run</Link>
    </section>
  )
}

function Matrix({ plan }: { plan: Plan }) {
  const seeds = [...new Set(plan.items.map(i => i.seed))], sizes = [...new Set(plan.items.map(i => i.members))]
  const color = { complete: 'var(--violet)', running: '#B3A2EE' } as Record<string, string>
  return (
    <div className="matrix" style={{ gridTemplateColumns: `auto repeat(${sizes.length}, 1fr)`, marginTop: 10 }}>
      <span />{sizes.map(s => <span key={s} className="head">n={s}</span>)}
      {seeds.map(seed => (
        <Fragment key={seed}>
          <span className="head">{seed}</span>
          {sizes.map(size => {
            const item = plan.items.find(i => i.seed === seed && i.members === size)
            const name = `Size ${size}, seed ${seed}: ${item?.status ?? 'not planned'}`
            const box = <i style={item && color[item.status] ? { background: color[item.status] } : item?.status === 'planned' ? { boxShadow: 'inset 0 0 0 1.5px #A79BC9' } : { background: '#E0692B' }} />
            return item?.run ? <Link key={size} className="cell" to={link({ id: item.run })} title={name} aria-label={name}>{box}</Link>
              : <span key={size} className="cell" title={name}>{box}</span>
          })}
        </Fragment>
      ))}
    </div>
  )
}

/** Registry order, so the list matches the colour key. */
const rank = (key: string) => (Object.keys(ARCHITECTURES).indexOf(key) + 1) || 99

function Coverage({ runs }: { runs: Run[] }) {
  const { index } = useLab()
  const sizes = [...new Set([1, 4, 8, 16, ...runs.map(r => r.members)])].sort((a, b) => a - b)
  const models = [...new Map([...index.baselines.map(b => [b.name, b.architecture] as const), ...runs.map(r => [r.model, r.architectures[0]] as const)])]
    .sort((a, b) => rank(a[1]) - rank(b[1]) || a[0].localeCompare(b[0]))
  const seedsOf = (model: string, size: number) => new Set(runs.filter(r => r.model === model && r.members === size && r.status === 'complete').map(r => r.seed)).size
  return (
    <>
      <div className="matrix" style={{ gridTemplateColumns: `minmax(96px, auto) repeat(${sizes.length}, 1fr)` }}>
        <span className="head" style={{ textAlign: 'left' }}>Model</span>{sizes.map(s => <span key={s} className="head">n={s}</span>)}
        {models.map(([model, arch]) => (
          <Fragment key={model}>
            <span>{model}</span>
            {sizes.map(s => {
              const n = seedsOf(model, s)
              return <span key={s} className="cell" title={`${model}, ${members(s)}: ${n} finished seed(s)`} aria-label={`${n} finished seeds`}>
                {Array.from({ length: n }, (_, i) => <i key={i} style={{ background: architecture(arch).color }} />)}</span>
            })}
          </Fragment>
        ))}
      </div>
      <p className="key"><span>One mark per finished seed.</span>{Object.values(ARCHITECTURES).map(a => <span key={a.label}><i style={{ background: a.color }} />{a.label}</span>)}</p>
    </>
  )
}

function Convergence({ run }: { run: Run | undefined }) {
  const { index } = useLab()
  const { curves } = useCurves(run ? [run] : [])
  const epochs = run && curves?.[run.id]
  const option = useMemo(() => lineChart({
    lines: [
      { name: 'Validation accuracy', color: run ? architectureOf(run).color : '#7B61D9', wash: true, points: (epochs ?? []).map(e => [e.epoch, e.val_accuracy]) },
    ],
    x: 'Epoch', y: '', format: v => `${Number(v.toFixed(1))}%`,
    reference: index.budget ? [{ x: index.budget.epochs, label: `Budget ${index.budget.epochs}` }] : [],
  }), [epochs, run, index.budget])
  if (!run) return <Panel title="Training budget" span={7}><Empty title="No run is longer than one learning-rate cycle"><p>Train one with <code>--epochs 300 --snapshot-every 100</code> to see how much a longer budget helps.</p></Empty></Panel>
  const last = run.cycles.at(-1)!
  return (
    <div className="panel span-7">
      <Figure name={`convergence-${run.folder}`} title="Training budget" height={210} option={option}
        note={<>{run.model}, {members(run.members)}, seed {run.seed}. {index.budget && <>Decision: {index.budget.epochs} epochs. </>}One seed only.</>}
        table={{ columns: ['Stop at epoch', 'Best epoch', 'Best validation accuracy (%)', 'Loss at best', 'Training loss at stop'], rows: run.cycles.map(c => [c.stop, c.best_epoch, c.best_accuracy, c.loss_at_best, c.train_loss_end]) }} />
      <div className="table-wrap" style={{ marginTop: 10 }}>
        <table aria-label="Best result per budget">
          <thead><tr><th>Budget</th><th className="num">Best accuracy</th><th className="num">Below longest</th><th className="num">Loss at best</th></tr></thead>
          <tbody>{run.cycles.map(c => <tr key={c.stop}><td>{c.stop} epochs</td><td className="num">{percent(c.best_accuracy)}</td><td className="num">{c === last ? '–' : `${decimal(last.best_accuracy - c.best_accuracy)} pt`}</td><td className="num">{decimal(c.loss_at_best, 4)}</td></tr>)}</tbody>
        </table>
      </div>
    </div>
  )
}

export function Overview() {
  const { index, runs, hiddenSmoke, smoke } = useLab()
  const done = runs.filter(r => r.status === 'complete')
  // Comparing across budgets would favour longer training, so the best run is taken within one group.
  const main = cohorts(runs).find(c => c.runs.some(r => r.epochs_planned === index.budget?.epochs)) ?? cohorts(runs)[0]
  const best = main && sortBy(independent(main.runs).used, r => r.best?.accuracy ?? null, true)[0]
  const plan = sortBy(index.plans.filter(p => p.started && p.items.length > 1), p => p.updated_at, true)[0]
  const planned = plan?.items ?? [], finished = planned.filter(i => i.status === 'complete').length
  const seconds = done.reduce((a, r) => a + (r.seconds ?? 0), 0)
  const convergence = sortBy(done.filter(r => r.cycles.length > 1), r => r.cycles.length, true)[0]
  const running = runs.filter(r => r.status === 'running').length
  return (
    <Page title="Overview" lead="Development results on validation and explore rows. Final test rows are never read.">
      {!runs.length && <Empty title="No full-length runs yet"><p>{hiddenSmoke} smoke tests are hidden. Turn them on in the sidebar to see how the pages work.</p></Empty>}
      <div className="bento">
        <Live runs={runs} />
        <div className="span-5 bento" style={{ alignContent: 'stretch' }}>
          <Tile span={6} tint="sage" label={main ? `Best validation, ${main.label.split(' · ')[0]}` : 'Best validation accuracy'} value={percent(best?.best?.accuracy)}
            detail={best ? <><Link to={link(best)}>{best.model}, n={best.members}, seed {best.seed}</Link>{best.smoke && ', smoke'}</> : 'No finished run'} />
          <Tile span={6} tint="peach" label="Compute so far" value={duration(seconds)} detail={`${done.length} finished${running ? `, ${running} training` : ''}${smoke ? ', smoke included' : ''}`} />
          <div className="tile tint-lavender span-12">
            <span className="tile-label">Baseline matrix{plan && `, ${plan.items[0].model}`}</span>
            <strong className="tile-value">{plan ? `${finished} of ${planned.length} runs` : 'Not started'}</strong>
            {plan ? <Matrix plan={plan} /> : <span className="tile-detail">No study plan has begun.</span>}
          </div>
        </div>
        <Convergence run={convergence} />
        <Panel title="Architecture coverage" span={5} note={smoke ? 'Finished runs, including smoke tests' : 'Finished full-length runs'}><Coverage runs={runs} /></Panel>
        <Panel title="Recent experiments" span={8} actions={<Link to="/experiments">All experiments</Link>}>
          <div className="table-wrap"><table aria-label="Recent experiments">
            <thead><tr><th>Model</th><th>Seed</th><th>Status</th><th className="num">Budget</th><th className="num">Best <RoleTag role="validation" /></th><th className="num">Updated</th></tr></thead>
            <tbody>{sortBy(runs, r => r.updated_at, true).slice(0, 6).map(r => (
              <tr key={r.id}><td><Link to={link(r)} style={{ color: 'inherit', textDecoration: 'none' }}><ModelName run={r} /></Link></td><td>{r.seed}</td><td><StatusPill status={r.status} /></td>
                <td className="num">{r.epochs_planned} epochs</td><td className="num">{percent(r.best?.accuracy)}</td><td className="num">{ago(r.updated_at)}</td></tr>))}</tbody>
          </table></div>
        </Panel>
        <Panel title="Milestones" span={4} note="Computed from the files">
          <ul className="milestones">{index.milestones.map(m => {
            const ok = m.value >= m.total
            return <li key={m.title}><span className={`mark ${ok ? 'done' : ''}`}>{ok && <Check size={14} aria-label="Done" />}</span><b>{m.title}</b><span className="num">{m.total > 1 && `${m.value}/${m.total}`}</span>
              {m.total > 1 && !ok ? <Progress value={m.value} total={m.total} label={m.title} /> : <small>{m.detail}</small>}</li>
          })}</ul>
        </Panel>
      </div>
    </Page>
  )
}
