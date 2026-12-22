import { useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { PruningCurve } from '../components/figures'
import { ShowSmoke } from '../components/ShowSmoke'
import { ArchitectureTag, Empty, Glyph, Page, Panel, RoleTag, Segmented, Select, SmokeTag } from '../components/ui'
import { directBaselines, sortBy, strategies, summarize } from '../lib/analysis'
import { useLab } from '../lib/data'
import { count, decimal, percent } from '../lib/format'
import { architecture, selector } from '../lib/registry'
import type { PruningExperiment } from '../lib/types'

export const experimentName = (p: PruningExperiment) => `${p.labels.join(' + ') || p.folder}${p.smoke ? ' (smoke)' : ''}, ${p.folder}`

export function Pruning() {
  const { pruning, index } = useLab()
  const [params, setParams] = useSearchParams()
  // An ensemble of one member has nothing to prune.
  const list = useMemo(() => sortBy(pruning.filter(p => !p.withheld && p.pool.length > 1), p => p.updated_at, true), [pruning])
  const withheld = pruning.filter(p => p.withheld).length
  const p = list.find(x => x.id === params.get('experiment')) ?? list[0]
  const lead = 'Which members to keep, measured on explore rows after the choice was frozen.'
  if (!p) return (
    <Page title="Pruning" lead={lead}>
      <Empty title="No full-length ensemble has been pruned yet" action={<ShowSmoke found={index.pruning.filter(x => x.smoke).length} />}>
        <p>When the size 4, 8 and 16 baselines are trained, choose members with <code>lutens select</code> and measure them with <code>lutens explore</code>, or run the same two steps of <code>study.py</code>. The results appear here.</p>
        <p>Finish every selection you plan to compare before the first <code>explore</code>.</p>
      </Empty>
      {withheld > 0 && <p className="note">{withheld} experiment(s) on protected rows are not shown.</p>}
    </Page>
  )
  return (
    <Page title="Pruning" lead={lead} actions={<Select label="Experiment" value={p.id} onChange={v => setParams({ experiment: v }, { replace: true })} options={list.map(x => ({ value: x.id, label: experimentName(x) }))} />}>
      <Explorer key={p.id} p={p} all={pruning} />
    </Page>
  )
}

function Explorer({ p, all }: { p: PruningExperiment; all: PruningExperiment[] }) {
  const methods = strategies(p)
  const [method, setMethod] = useState(methods.includes('greedy') ? 'greedy' : methods[0])
  const sizes = [...new Set(p.results.filter(r => r.selector === method).map(r => r.keep))].sort((a, b) => a - b)
  const [wanted, setKeep] = useState(Math.max(1, Math.floor(p.pool.length / 2)))
  const keep = sizes.includes(wanted) ? wanted : sizes.at(-1) ?? p.pool.length
  const role = p.explored ? 'explore' : 'select'
  const same = p.results.filter(r => r.selector === method && r.keep === keep)
  const shown = same[0], kept = new Set(shown?.members)
  const full = p.results.find(r => r.selector === 'unpruned')
  const direct = directBaselines(p, all).filter(b => b.keep === keep)
  const mean = (f: (r: (typeof same)[number]) => number | null | undefined) => summarize(same.map(r => f(r) ?? null))?.mean ?? null
  const rows = [
    { name: `Full ensemble, ${p.pool.length} members`, accuracy: full?.[role]?.accuracy, loss: full?.[role]?.loss, luts: full?.luts },
    ...methods.map(m => {
      const list = p.results.filter(r => r.selector === m && r.keep === keep), avg = (f: (r: (typeof list)[number]) => number | null | undefined) => summarize(list.map(r => f(r) ?? null))?.mean
      return { name: `${selector(m).label}, keep ${keep}${list.length > 1 ? ` (mean of ${list.length})` : ''}`, accuracy: avg(r => r[role]?.accuracy), loss: avg(r => r[role]?.loss), luts: avg(r => r.luts), missing: !list.length }
    }).filter(r => !r.missing),
    ...direct.map(b => ({ name: `Trained directly, ${b.label}`, accuracy: b.accuracy, loss: b.loss, luts: null })),
  ]
  return (
    <>
      {p.problems.map(x => <p key={x} className="banner banner-warn">{x}</p>)}
      <div className="bento">
        <div className="panel span-7"><PruningCurve experiment={p} all={all} role={role} height={430} note={<><RoleTag role={p.explored ? 'explore' : 'selection'} /> {p.explored ? 'Random shows the mean and full range of its seeds.' : 'Not explored yet, so these values are optimistic.'}</>} /></div>
        <Panel title={`Kept by ${selector(method).label.toLowerCase()}`} span={5} note={selector(method).note} actions={p.smoke && <SmokeTag />}>
          <div className="filters" style={{ marginBottom: 14 }}>
            <Segmented label="Strategy" value={method} onChange={setMethod} options={methods.map(m => ({ value: m, label: selector(m).label }))} />
            <Select label="Keep" value={String(keep)} onChange={v => setKeep(Number(v))} options={sizes.map(s => ({ value: String(s), label: `${s} of ${p.pool.length}` }))} />
          </div>
          <div style={{ display: 'flex', gap: 18, alignItems: 'center', marginBottom: 16 }}>
            <Glyph total={p.pool.length} kept={[...kept]} color={architecture(p.pool[0].architecture).color} size="large" />
            <div><strong className="tile-value">{percent(mean(r => r[role]?.accuracy))}</strong><p className="note">{same.length > 1 ? `Mean of ${same.length} seeds. Members of seed ${shown?.seed} are shown.` : `${decimal((mean(r => r[role]?.accuracy) ?? NaN) - (full?.[role]?.accuracy ?? NaN)).replace('NaN', '–')} points against all ${p.pool.length} members`}</p></div>
          </div>
          <div className="pool">{p.pool.map((m, i) => (
            <div key={i} className={`member ${kept.has(i) ? '' : 'out'}`} style={kept.has(i) ? { borderColor: architecture(m.architecture).color } : undefined}>
              <b>#{i}<span>{kept.has(i) ? 'kept' : 'out'}</span></b>{p.contribution[i].solo === null ? architecture(m.architecture).label : `${decimal(p.contribution[i].solo, 1)}% alone`}
            </div>))}</div>
        </Panel>
        <Panel title={`Comparison at ${keep} members`} span={6} note={<RoleTag role={p.explored ? 'explore' : 'selection'} />}>
          <div className="table-wrap"><table aria-label="Comparison at this size"><thead><tr><th>Ensemble</th><th className="num">Accuracy</th><th className="num">Loss</th><th className="num">Est. LUTs</th></tr></thead>
            <tbody>{rows.map(r => <tr key={r.name}><td>{r.name}</td><td className="num">{percent(r.accuracy)}</td><td className="num">{decimal(r.loss, 4)}</td><td className="num">{count(r.luts)}</td></tr>)}</tbody></table></div>
          {!direct.length && <p className="note" style={{ marginTop: 10 }}>No ensemble trained directly at {keep} members was scored on the same rows. It needs its own <code>select</code> and <code>explore</code>.</p>}
        </Panel>
        <Panel title="Member contribution" span={6} note={<><RoleTag role="selection" /> From saved subset results</>}>
          <div className="table-wrap" style={{ maxHeight: 320 }}><table aria-label="Member contribution"><thead><tr><th>Member</th><th>Architecture</th><th className="num">Alone</th><th className="num" title="How much the loss of the full sum rises when only this member is removed">Loss if removed</th><th className="num">Est. LUTs</th></tr></thead>
            <tbody>{p.contribution.map((c, i) => <tr key={i}><td>#{i}</td><td><ArchitectureTag name={p.pool[i].architecture} /></td><td className="num">{percent(c.solo)}</td><td className="num">{c.loss_without === null ? '–' : `${c.loss_without >= 0 ? '+' : ''}${c.loss_without.toFixed(4)}`}</td><td className="num">{count(p.pool[i].luts)}</td></tr>)}</tbody></table></div>
          <p className="note" style={{ marginTop: 10 }}>A dash means that subset was not saved. Diversity between members is not saved by any tool yet.</p>
        </Panel>
        {p.runs.length > 0 && <p className="note span-12">Members come from {p.runs.map((r, i) => <span key={r}>{i > 0 && ', '}<Link to={`/experiments/${encodeURIComponent(r)}`}>{p.labels[i] ?? r}</Link></span>)}.</p>}
      </div>
    </>
  )
}
