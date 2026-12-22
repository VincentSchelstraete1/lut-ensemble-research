import { useState } from 'react'
import { DataTable, type Column } from '../components/DataTable'
import { CostParts, Tradeoff } from '../components/figures'
import { ShowSmoke } from '../components/ShowSmoke'
import { ArchitectureTag, Empty, Facts, Page, Panel, RoleTag, Segmented, Select, SmokeTag } from '../components/ui'
import { addsUp, againstEstimate, eachOnce, fits, hardwareGroup, kindOf, partsOf, sameAgainstMixed, type Resource, type Split } from '../lib/analysis'
import { useLab } from '../lib/data'
import { count, percent } from '../lib/format'
import { architecture, HARDWARE_METRICS, partLabel, selector, STAGES } from '../lib/registry'
import type { Hardware, Num, Stage } from '../lib/types'

const BARS = 14

export function StageTag({ stage }: { stage: Stage }) {
  const s = STAGES[stage], fill = { hollow: 'transparent', half: '#8B859C66', solid: '#4F4A63' }[s.fill]
  return <span className="arch" title={s.note}><i style={{ background: fill, boxShadow: 'inset 0 0 0 1.5px #4F4A63' }} />{s.label}</span>
}
const kinds = (h: Hardware) => (kindOf(h) === 'mixed' ? h.architectures.map(a => architecture(a).label).join(' + ') : null)
const difference = (estimate: Num, tool: Num) => (estimate === null || !tool ? '–' : `${estimate >= tool ? '+' : '−'}${Math.abs(100 * (estimate / tool - 1)).toFixed(1)}%`)

/** The complete circuit on one side and its parts on the other, so nobody mistakes one for the other. */
function OneCircuit({ items }: { items: Hardware[] }) {
  const [wanted, setWanted] = useState('')
  const h = items.find(x => x.id === wanted) ?? items[0]
  const names = [...new Set([...Object.keys(h.components), ...Object.keys(h.component_flip_flops)])]
  const cell = (parts: Record<string, Num>, k: string) => (k in parts ? count(parts[k]) : '')
  return (
    <Panel title="One circuit and its parts">
      <Select label="Circuit" value={h.id} onChange={setWanted} options={items.map(x => ({ value: x.id, label: `${x.label} (${STAGES[x.stage].label.toLowerCase()})` }))} />
      <div className="bento" style={{ marginTop: 16 }}>
        <section className="span-5" style={{ minWidth: 0 }} aria-label="Complete circuit">
          <h3>Complete circuit</h3>
          <Facts items={[
            ['Stage', <StageTag key="s" stage={h.stage} />], ['Members', h.members], ['Architecture', kinds(h) ?? <ArchitectureTag key="a" name={h.architecture} />],
            ...HARDWARE_METRICS.map(m => [m.label, m.format(m.get(h))] as [string, string]),
            ['Same outputs as the network', h.verified ? 'Yes, RTL simulation' : 'Not checked'], ['FPGA', h.part], ['Not included', h.excludes.join('; ') || null],
          ]} />
        </section>
        <section className="span-7" style={{ minWidth: 0 }} aria-label="Parts">
          <h3>Parts, to explain it</h3>
          <p className="note">{h.stage === 'estimated' ? 'Never compare a part with a complete circuit.' : 'Measured parts need not add up to the circuit, because Vivado moves logic between them.'}</p>
          <div className="table-wrap"><table aria-label="Parts of the circuit"><thead><tr><th>By function</th><th className="num">LUTs</th><th className="num">Flip-flops</th></tr></thead>
            <tbody>{names.map(k => <tr key={k}><td>{partLabel(k)}</td><td className="num">{cell(h.components, k)}</td><td className="num">{cell(h.component_flip_flops, k)}</td></tr>)}</tbody></table></div>
          {h.member_costs.length > 0 && <div className="table-wrap" style={{ maxHeight: 300, marginTop: 14 }}><table aria-label="Cost by member"><thead><tr><th>By kept member</th><th>Architecture</th><th className="num">LUTs</th><th className="num">Flip-flops</th></tr></thead>
            <tbody>{h.member_costs.map(m => <tr key={m.position}><td>#{m.position}</td><td><ArchitectureTag name={m.architecture} /></td><td className="num">{count(m.luts)}</td><td className="num">{count(m.flip_flops)}</td></tr>)}</tbody></table></div>}
        </section>
      </div>
      {h.notes.length > 0 && <ul className="note" style={{ paddingLeft: 18 }}>{h.notes.map(n => <li key={n}>{n}</li>)}</ul>}
    </Panel>
  )
}

export function HardwarePage() {
  const { hardware, index } = useLab()
  const [metricKey, setMetric] = useState('luts'), [log, setLog] = useState(false), [limits, setLimits] = useState<Record<string, string>>({})
  const [hidden, setHidden] = useState<Stage[]>([]), [split, setSplit] = useState<Split>('stage'), [resource, setResource] = useState<Resource>('luts')
  const ours = hardware.filter(h => h.origin === 'experiment'), reference = hardware.filter(h => h.origin === 'reference')
  // Accuracies from different rows or budgets never share a chart.
  const [wanted, setWanted] = useState('')
  const found = new Map<string, { label: string; items: Hardware[] }>()
  for (const h of ours) {
    const g = hardwareGroup(h, index) ?? { key: 'none', label: 'Accuracy not measured' }
    found.set(g.key, { label: g.label, items: [...(found.get(g.key)?.items ?? []), h] })
  }
  const list = [...found].sort((a, b) => Number(a[1].items[0].smoke) - Number(b[1].items[0].smoke) || b[1].items.length - a[1].items.length)
  const [groupKey, group] = list.find(([k]) => k === wanted) ?? list[0] ?? ['', { label: '', items: [] }]
  const role = group.items[0]?.accuracy_role ?? 'validation'
  const metric = HARDWARE_METRICS.find(m => m.key === metricKey)!
  const measured = HARDWARE_METRICS.filter(m => m.key in limits || group.items.some(h => m.get(h) !== null))
  const budgets = measured.flatMap(m => { const v = Number(limits[m.key]); return limits[m.key]?.trim() && Number.isFinite(v) && v > 0 ? [{ metric: m, limit: v }] : [] })
  const limit = budgets.find(b => b.metric.key === metricKey)?.limit ?? null
  const inRole = group.items.filter(h => !hidden.includes(h.stage))
  const shown = inRole.filter(h => fits(h, budgets)), drawable = shown.filter(h => h.accuracy !== null && metric.get(h) !== null)
  const against = sameAgainstMixed(shown, metric), pairs = againstEstimate(hardware)
  // Parts do not depend on accuracy, so these two show the circuits of every group.
  const every = eachOnce([...shown, ...ours].filter(h => !hidden.includes(h.stage) && fits(h, budgets)))
  const stacked = every.filter(h => addsUp(h, resource)).sort((a, b) => a[resource]! - b[resource]!)
  const detailed = [...every.sort((a, b) => (b.accuracy ?? -1) - (a.accuracy ?? -1)), ...reference].filter(h => Object.keys(partsOf(h, 'luts')).length > 0)
  const columns = (withAccuracy: boolean): Column<Hardware>[] => [
    { key: 'label', label: 'Circuit', sort: h => h.label, cell: h => <>{h.label} {h.smoke && <SmokeTag />}{h.chosen_by.length > 0 && <><br /><small>Chosen by {h.chosen_by.map(s => (s === 'unpruned' ? 'no pruning' : selector(s).label)).join(', ')}</small></>}</> },
    ...(withAccuracy ? [{ key: 'architecture', label: 'Architecture', sort: (h: Hardware) => h.architecture ?? '', cell: (h: Hardware) => kinds(h) ?? <ArchitectureTag name={h.architecture} /> },
    { key: 'accuracy', label: 'Accuracy', number: true, sort: (h: Hardware) => h.accuracy, cell: (h: Hardware) => percent(h.accuracy) }] : []),
    { key: 'stage', label: 'Stage', sort: h => h.stage, cell: h => <StageTag stage={h.stage} /> },
    ...HARDWARE_METRICS.map(m => ({ key: m.key, label: m.label, number: true, sort: m.get, cell: (h: Hardware) => m.format(m.get(h)) })),
  ]
  const winner = (h: Hardware | null) => (h ? <>{percent(h.accuracy)}<br /><small>{h.label}, {metric.format(metric.get(h))}</small></> : 'None fits')
  return (
    <Page title="Hardware" lead="Estimates, synthesis and placed-and-routed results stay apart. A dash means unknown, never zero.">
      {ours.length ? <>
        <div className="filters">
          <Select label="Comparable group" value={groupKey} onChange={v => { setWanted(v); setLimits({}) }} options={list.map(([value, g]) => ({ value, label: `${g.label} (${g.items.length})` }))} />
          <Select label="Resource in the chart" value={metricKey} onChange={setMetric} options={HARDWARE_METRICS.map(m => ({ value: m.key, label: m.label }))} />
          <div className="select"><span>One frontier for each</span><Segmented label="One frontier for each" value={split} onChange={setSplit} options={[{ value: 'stage', label: 'Stage' }, { value: 'kind', label: 'One or mixed' }, { value: 'architecture', label: 'Architecture' }]} /></div>
          <div className="checks">
            {(Object.keys(STAGES) as Stage[]).map(s => <label key={s}><input type="checkbox" checked={!hidden.includes(s)} onChange={() => setHidden(h => (h.includes(s) ? h.filter(x => x !== s) : [...h, s]))} /><StageTag stage={s} /></label>)}
            <label><input type="checkbox" checked={log} onChange={e => setLog(e.target.checked)} />Log scale</label>
          </div>
        </div>
        {measured.length > 0 && <fieldset><legend>Budgets. A circuit must meet all of them, and an unknown value never does.</legend><div className="filters">
          {measured.map(m => <label key={m.key} className="field">{m.axis}, {m.better === 'low' ? 'at most' : 'at least'}<input inputMode="decimal" placeholder="No limit" value={limits[m.key] ?? ''} onChange={e => setLimits({ ...limits, [m.key]: e.target.value })} style={{ width: 170 }} /></label>)}
          {budgets.length > 0 && <button type="button" className="button" onClick={() => setLimits({})}>Clear budgets</button>}
        </div></fieldset>}
        <Panel>{drawable.length ? <Tradeoff items={shown} metric={metric} log={log} limit={limit} split={split} note={<><RoleTag role={role} /> {drawable.length} circuit{drawable.length > 1 ? 's' : ''}. A frontier joins the circuits that no other one in it beats on both axes.</>} />
          : <Empty title={`No circuit with a known accuracy and ${metric.label === 'LUTs' ? 'LUT count' : metric.label.toLowerCase()}${budgets.length ? ' within these budgets' : ''}`}><p>Speed, DSPs and BRAMs need Vivado reports.</p></Empty>}</Panel>
        <Panel title="One architecture or mixed" note={against.length ? <><RoleTag role={role} /> The most accurate circuit of each kind at every cost where either one improves. One run each, so a difference can be chance.</> : undefined}>
          {against.length ? <div className="table-wrap"><table aria-label="One architecture or mixed"><thead><tr><th>Stage</th><th className="num">{metric.axis}, {metric.better === 'low' ? 'at most' : 'at least'}</th><th>Best of one architecture</th><th>Best mixed</th><th className="num">Mixed minus one</th></tr></thead>
            <tbody>{against.map(r => <tr key={`${r.stage}${r.budget}`}><td><StageTag stage={r.stage} /></td><td className="num">{metric.format(r.budget)}</td><td>{winner(r.same)}</td><td>{winner(r.mixed)}</td>
              <td className="num">{r.same && r.mixed ? `${r.mixed.accuracy! < r.same.accuracy! ? '−' : '+'}${Math.abs(r.mixed.accuracy! - r.same.accuracy!).toFixed(2)}` : '–'}</td></tr>)}</tbody></table></div>
            : <Empty title="This group does not have both kinds yet"><p>It needs ensembles of one architecture and ensembles that mix architectures, trained and measured the same way. Pools of separately trained runs have no circuit, so they have no cost.</p></Empty>}
        </Panel>
        <Panel>{stacked.length ? <CostParts items={stacked.slice(0, BARS)} resource={resource} note={<>Every estimated circuit that lists its parts. They add up exactly. {stacked.length > BARS ? `The ${BARS} smallest of ${stacked.length}.` : ''} <Segmented label="Parts of" value={resource} onChange={setResource} options={[{ value: 'luts', label: 'LUTs' }, { value: 'flip_flops', label: 'Flip-flops' }]} /></>} />
          : <Empty title="No estimated circuit lists its parts"><p>Write its design with <code>lutens export RUN --out runs/rtl/NAME</code>.</p></Empty>}</Panel>
        {detailed.length > 0 && <OneCircuit items={detailed} />}
        <Panel title="Candidates" note={budgets.length ? `${shown.length} of ${inRole.length} meet every budget` : undefined}>
          <DataTable label="Hardware candidates" columns={columns(true)} items={shown} id={h => h.id} initial={{ key: 'accuracy', descending: true }} /></Panel>
      </> : <Empty title="No cost record for a full-length model yet" action={<ShowSmoke found={index.hardware.filter(h => h.smoke).length} />}>
        <p>Write the design of a finished run into a runs folder:</p><p><code>lutens export RUN --out runs/rtl/NAME</code></p><p>For Vivado results, see <code>docs/HARDWARE.md</code>.</p></Empty>}
      <Panel title="Estimates against Vivado" note="The same weights and members, once by formula and once by the tool. This is the only evidence for how far estimates can be trusted.">
        {pairs.length ? <div className="table-wrap"><table aria-label="Estimates against Vivado"><thead><tr><th>Circuit</th><th>Vivado stage</th><th className="num">LUTs, Vivado</th><th className="num">Estimate</th><th className="num">Off by</th><th className="num">Flip-flops, Vivado</th><th className="num">In our design</th></tr></thead>
          <tbody>{pairs.map(({ tool: t, estimate: e }) => <tr key={t.id}><td>{t.label}{t.smoke && <> <SmokeTag /></>}</td><td><StageTag stage={t.stage} /></td><td className="num">{count(t.luts)}</td><td className="num">{count(e.luts)}</td><td className="num">{difference(e.luts, t.luts)}</td><td className="num">{count(t.flip_flops)}</td><td className="num">{count(e.flip_flops)}</td></tr>)}</tbody></table></div>
          : <Empty title="No circuit has both yet"><p>Prepare one with <code>lutens vivado</code>, run it on a machine with Vivado, and read it with <code>lutens import</code>.</p></Empty>}
      </Panel>
      <Panel title="Reference circuit" note="LogicNet-S with the weights its authors published. It has no accuracy on our rows, so it is not in the chart.">
        <DataTable label="Reference circuits" columns={columns(false)} items={reference} id={h => h.id} /></Panel>
      <Panel title="Before comparing"><p className="note">Estimates treat every lookup table as random logic. Vivado can simplify learned tables by an amount that differs between architectures, so do not rank architectures by estimates alone. Speed comes from out-of-context runs, without pins or the limits of the clock network.</p></Panel>
    </Page>
  )
}
