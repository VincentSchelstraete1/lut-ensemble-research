import { useState } from 'react'
import { DataTable, type Column } from '../components/DataTable'
import { Tradeoff } from '../components/figures'
import { ShowSmoke } from '../components/ShowSmoke'
import { ArchitectureTag, Empty, Page, Panel, RoleTag, Select, SmokeTag } from '../components/ui'
import { hardwareGroup } from '../lib/analysis'
import { useLab } from '../lib/data'
import { percent } from '../lib/format'
import { HARDWARE_METRICS, STAGES } from '../lib/registry'
import type { Hardware, Stage } from '../lib/types'

export function StageTag({ stage }: { stage: Stage }) {
  const s = STAGES[stage], fill = { hollow: 'transparent', half: '#8B859C66', solid: '#4F4A63' }[s.fill]
  return <span className="arch" title={s.note}><i style={{ background: fill, boxShadow: 'inset 0 0 0 1.5px #4F4A63' }} />{s.label}</span>
}

export function HardwarePage() {
  const { hardware, index } = useLab()
  const [metricKey, setMetric] = useState('luts'), [log, setLog] = useState(false), [limitText, setLimit] = useState('')
  const [hidden, setHidden] = useState<Stage[]>([])
  const ours = hardware.filter(h => h.origin === 'experiment'), reference = hardware.filter(h => h.origin === 'reference')
  // Accuracies from different rows or budgets never share a chart.
  const [wanted, setWanted] = useState('')
  const found = new Map<string, { label: string; items: Hardware[] }>()
  for (const h of ours) {
    const g = hardwareGroup(h, index) ?? { key: 'none', label: 'Accuracy unknown' }
    found.set(g.key, { label: g.label, items: [...(found.get(g.key)?.items ?? []), h] })
  }
  const list = [...found].sort((a, b) => Number(a[1].items[0].smoke) - Number(b[1].items[0].smoke) || b[1].items.length - a[1].items.length)
  const [groupKey, group] = list.find(([k]) => k === wanted) ?? list[0] ?? ['', { label: '', items: [] }]
  const role = group.items[0]?.accuracy_role ?? 'validation'
  const metric = HARDWARE_METRICS.find(m => m.key === metricKey)!
  const number = Number(limitText), limit = limitText.trim() && Number.isFinite(number) && number > 0 ? number : null
  const inRole = group.items.filter(h => !hidden.includes(h.stage))
  // A candidate with an unknown value cannot be said to fit a budget.
  const fits = (h: Hardware) => { const v = metric.get(h); return limit === null || (v !== null && (metric.better === 'low' ? v <= limit : v >= limit)) }
  const shown = inRole.filter(fits), drawable = shown.filter(h => h.accuracy !== null && metric.get(h) !== null)
  const columns = (withAccuracy: boolean): Column<Hardware>[] => [
    { key: 'label', label: 'Circuit', sort: h => h.label, cell: h => <>{h.label} {h.smoke && <SmokeTag />}</> },
    ...(withAccuracy ? [{ key: 'architecture', label: 'Architecture', sort: (h: Hardware) => h.architecture ?? '', cell: (h: Hardware) => <ArchitectureTag name={h.architecture} /> },
    { key: 'accuracy', label: 'Accuracy', number: true, sort: (h: Hardware) => h.accuracy, cell: (h: Hardware) => percent(h.accuracy) }] : []),
    { key: 'stage', label: 'Stage', sort: h => h.stage, cell: h => <StageTag stage={h.stage} /> },
    ...HARDWARE_METRICS.map(m => ({ key: m.key, label: m.label, number: true, sort: m.get, cell: (h: Hardware) => m.format(m.get(h)) })),
  ]
  const word = metric.better === 'low' ? 'At most' : 'At least'
  return (
    <Page title="Hardware" lead="Estimates, synthesis and placed-and-routed results stay apart. A dash means unknown, never zero.">
      {ours.length ? <>
        <div className="filters">
          <Select label="Comparable group" value={groupKey} onChange={setWanted} options={list.map(([value, g]) => ({ value, label: `${g.label} (${g.items.length})` }))} />
          <Select label="Resource" value={metricKey} onChange={v => { setMetric(v); setLimit('') }} options={HARDWARE_METRICS.map(m => ({ value: m.key, label: m.label }))} />
          <label className="field">{word} ({metric.axis})<input inputMode="decimal" placeholder="No limit" value={limitText} onChange={e => setLimit(e.target.value)} style={{ width: 150 }} /></label>
          <div className="checks">
            {(Object.keys(STAGES) as Stage[]).map(s => <label key={s}><input type="checkbox" checked={!hidden.includes(s)} onChange={() => setHidden(h => (h.includes(s) ? h.filter(x => x !== s) : [...h, s]))} /><StageTag stage={s} /></label>)}
            <label><input type="checkbox" checked={log} onChange={e => setLog(e.target.checked)} />Log scale</label>
          </div>
        </div>
        <Panel>{drawable.length ? <Tradeoff items={shown} metric={metric} log={log} limit={limit} note={<><RoleTag role={role} /> {drawable.length} circuit{drawable.length > 1 ? 's' : ''}. The line joins circuits that no other one beats on both axes.</>} />
          : <Empty title={`No circuit with a known ${metric.label === 'LUTs' ? 'LUT count' : metric.label.toLowerCase()}${limit === null ? '' : ' within this budget'}`}><p>Estimates only cover LUTs. The other measures need Vivado reports.</p></Empty>}</Panel>
        <Panel title="Candidates" note={limit === null ? undefined : `${shown.length} of ${inRole.length} fit the budget`}>
          <DataTable label="Hardware candidates" columns={columns(true)} items={shown} id={h => h.id} initial={{ key: 'accuracy', descending: true }} /></Panel>
      </> : <Empty title="No cost record for a full-length model yet" action={<ShowSmoke found={index.hardware.filter(h => h.smoke).length} />}>
        <p>Save an estimate for a finished run, named after its checkpoint:</p><p><code>lutens cost RUN &gt; runs/hardware/CHECKPOINT_HASH.json</code></p><p>Vivado reports are shown the same way. See <code>dashboard/README.md</code>.</p></Empty>}
      <Panel title="Reference circuit" note="A real Vivado result archived by the LogicNets authors, read by lutens. It has no accuracy on our rows, so it is not in the chart.">
        <DataTable label="Reference circuits" columns={columns(false)} items={reference} id={h => h.id} /></Panel>
      <Panel title="Before comparing"><p className="note">Estimates treat every lookup table as random logic. Vivado can simplify learned tables by an amount that differs between architectures, so do not rank architectures by estimates alone. The one circuit checked so far was estimated at 248 LUTs and placed at 244.</p></Panel>
    </Page>
  )
}
