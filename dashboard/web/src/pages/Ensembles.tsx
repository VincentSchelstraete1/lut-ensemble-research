import { useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Command } from '../components/Copy'
import { MemberAccuracy, PairTable, RecallByClass, Confusion } from '../components/figures'
import { ShowSmoke } from '../components/ShowSmoke'
import { ArchitectureTag, Empty, Facts, Glyph, Page, Panel, RoleTag, Segmented, Select, SmokeTag, Tile } from '../components/ui'
import { sameMembers, selectionPath, sortBy, strategies } from '../lib/analysis'
import { useLab } from '../lib/data'
import { correlation, count, dateTime, percent, short } from '../lib/format'
import { architecture, PAIR_MEASURES, selector } from '../lib/registry'
import type { Analysis, PruningExperiment } from '../lib/types'

const name = (a: Analysis) => `${a.labels.join(' + ')}${a.smoke ? ' (smoke)' : ''}, ${a.folder}`

export function Ensembles() {
  const { analyses, index, pruning } = useLab()
  const [params, setParams] = useSearchParams()
  const list = useMemo(() => sortBy(analyses, a => a.updated_at, true), [analyses])
  const a = list.find(x => x.id === params.get('analysis')) ?? list[0]
  const lead = 'How the members of an ensemble differ and complete each other. Selection rows only, so explore rows stay unseen until a choice is frozen.'
  if (!a) return (
    <Page title="Ensemble explorer" lead={lead}>
      <Empty title="No ensemble has been analyzed yet" action={<ShowSmoke found={index.analyses.filter(x => x.smoke).length} />}>
        <p>This reads a finished ensemble and changes nothing in its folder:</p>
        <Command text="lutens analyze RUN --out runs/analysis/NAME" label="Copy command" />
      </Empty>
    </Page>
  )
  return (
    <Page title="Ensemble explorer" lead={lead} actions={<Select label="Ensemble" value={a.id} onChange={v => setParams({ analysis: v }, { replace: true })} options={list.map(x => ({ value: x.id, label: name(x) }))} />}>
      {params.has('analysis') && a.id !== params.get('analysis') && <p className="banner banner-warn">The linked analysis was not found, or it is a hidden smoke test. This is the newest one.</p>}
      <Explorer key={a.id} a={a} experiments={pruning.filter(p => sameMembers(p, a))} />
    </Page>
  )
}

function Explorer({ a, experiments }: { a: Analysis; experiments: PruningExperiment[] }) {
  const [measure, setMeasure] = useState(PAIR_MEASURES[0].key), [who, setWho] = useState('all')
  const e = a.ensemble, n = a.pool.length, best = a.members.findIndex(m => m.accuracy === e.best_member)
  return (
    <div className="bento">
      <Tile tint="lavender" label={`All ${n} together`} value={percent(e.accuracy)} detail={<><RoleTag role="selection" /> {a.smoke && <SmokeTag />}</>} />
      <Tile tint="sage" label="One member, on average" value={percent(e.mean_member)} detail={`Best: member ${best} with ${percent(e.best_member)}`} />
      <Tile tint="sky" label="At least one member is right" value={percent(e.any_member)} detail={<span title="The limit for rules that pass on one member's answer per row. A sum can be right where every single member is wrong.">{percent(e.missed)} of rows: known to a member, lost in the sum</span>} />
      <Tile tint="peach" label="Mean agreement of two members" value={percent(e.mean_agreement)} detail={`Mean error correlation ${e.mean_error_correlation === null ? '–' : correlation(e.mean_error_correlation)}`} />

      <div className="panel span-5"><MemberAccuracy analysis={a} height={300} note="Tied classes share the credit" /></div>
      <Panel title="What each member contributes" span={7} note="Without: the ensemble after removing only this member">
        <div className="table-wrap" style={{ maxHeight: 330 }}><table aria-label="Member contribution">
          <thead><tr><th>Member</th><th>Architecture</th><th className="num">Alone</th><th className="num" title="Rows where its highest score is shared by two or more classes">Tied rows</th><th className="num">Est. LUTs</th><th className="num">Without</th><th className="num" title="How much the loss changes when only this member is removed">Loss change</th></tr></thead>
          <tbody>{a.members.map((m, i) => (
            <tr key={i}><td>#{i}</td><td><ArchitectureTag name={a.pool[i].architecture} /></td><td className="num">{percent(m.accuracy)}</td><td className="num">{percent(m.tied_rows)}</td><td className="num">{count(a.pool[i].luts)}</td>
              <td className="num">{percent(m.accuracy_without)}</td><td className="num">{m.loss_without === null ? '–' : `${m.loss_without >= e.loss ? '+' : '−'}${Math.abs(m.loss_without - e.loss).toFixed(4)}`}</td></tr>))}</tbody>
        </table></div>
      </Panel>

      {n > 1 ? <div className="panel span-6">
        <PairTable analysis={a} measure={measure} height={340} note={PAIR_MEASURES.find(m => m.key === measure)!.note} />
        <div style={{ marginTop: 12 }}><Segmented label="Measure" value={measure} onChange={setMeasure} options={PAIR_MEASURES.map(m => ({ value: m.key, label: m.label }))} /></div>
      </div> : <Panel title="Pairs of members" span={6}><Empty title="One member has no pair" /></Panel>}
      <div className="panel span-6"><RecallByClass analysis={a} height={392} note="Share of each true class that is recognized" /></div>

      <div className="panel span-6">
        <Confusion analysis={a} member={who === 'all' ? null : Number(who)} height={340} note="Each row adds up to 100% of that true class" />
        <div style={{ marginTop: 12 }}><Select label="Predictions of" value={who} onChange={setWho} options={[{ value: 'all', label: 'All members together' }, ...a.pool.map((m, i) => ({ value: String(i), label: `Member ${i}, ${architecture(m.architecture).label}` }))]} /></div>
      </div>
      <Paths a={a} experiments={experiments} />

      <Panel title="Provenance" note="As recorded by lutens analyze">
        <Facts items={[
          ['Rows', `${count(a.rows)} selection rows, split ${a.protocol}`],
          ['Members from', a.labels.map((l, i) => <span key={l}>{i > 0 && ', '}{l} <code>{short(a.checkpoints[i])}</code></span>)],
          ['Commit', <><code>{short(a.provenance.commit as string, 12)}</code>{a.provenance.dirty === true ? ' with uncommitted changes' : ''}</>],
          ['Written', dateTime(a.updated_at)], ['Folder', <code>{a.path}</code>],
        ]} />
      </Panel>
    </div>
  )
}

/** Which members stay as the ensemble shrinks, for every strategy that was saved. */
function Paths({ a, experiments }: { a: Analysis; experiments: PruningExperiment[] }) {
  const [id, setId] = useState(''), [wanted, setMethod] = useState('greedy')
  const p = experiments.find(x => x.id === id) ?? experiments[0]
  const title = 'Selection and removal'
  if (!p) return (
    <Panel title={title} span={6}><Empty title="No members were chosen from this ensemble yet">
      <p>Choose members with <code>lutens select</code>. This panel then shows who stays and who leaves at every size.</p></Empty></Panel>
  )
  const methods = strategies(p), method = methods.includes(wanted) ? wanted : methods[0]
  const steps = selectionPath(p, method), colors = a.pool.map(m => architecture(m.architecture).color)
  return (
    <Panel title={title} span={6} note={<><RoleTag role="selection" /> {selector(method).note}{method === 'random' && steps[0] && `. Seed ${steps[0].seed} is shown`}</>} actions={<Link to={`/pruning?experiment=${encodeURIComponent(p.id)}`}>Open in Pruning</Link>}>
      <div className="filters" style={{ marginBottom: 14 }}>
        <Segmented label="Strategy" value={method} onChange={setMethod} options={methods.map(m => ({ value: m, label: selector(m).label }))} />
        {experiments.length > 1 && <Select label="Experiment" value={p.id} onChange={setId} options={experiments.map(x => ({ value: x.id, label: `${x.folder}, ${x.combiner}` }))} />}
      </div>
      <div className="table-wrap" style={{ maxHeight: 330 }}><table className="path" aria-label="Members kept at each size">
        <thead><tr><th className="num">Kept</th>{a.pool.map((_, i) => <th key={i}>#{i}</th>)}<th className="num">Accuracy</th></tr></thead>
        <tbody>{steps.map(s => (
          <tr key={s.keep}><td className="num">{s.keep}</td>{a.pool.map((_, i) => {
            const stays = s.members.includes(i)
            return <td key={i}><i role="img" aria-label={stays ? 'kept' : 'removed'} style={stays ? { background: colors[i] } : { boxShadow: `inset 0 0 0 1.5px ${colors[i]}55` }} /></td>
          })}<td className="num">{percent(s.select?.accuracy)}</td></tr>))}</tbody>
      </table></div>
      <p className="note" style={{ marginTop: 10 }}><Glyph total={1} color="#8B859C" /> kept, open cells removed. Accuracy is on the rows that chose the members, so it is optimistic.</p>
    </Panel>
  )
}
