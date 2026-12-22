import { useMemo, useState } from 'react'
import { useSearchParams } from 'react-router-dom'
import { DataTable, type Column } from '../components/DataTable'
import { BySize, CURVES, LearningCurves, type CurveKey } from '../components/figures'
import { SeedTable } from '../components/SeedTable'
import { ArchitectureTag, Empty, Glyph, Page, Panel, RoleTag, Segmented, Select } from '../components/ui'
import { cohorts, groups, independent, modelNames, summarize, type Group } from '../lib/analysis'
import { useCurves, useLab } from '../lib/data'
import { count, decimal, duration } from '../lib/format'
import { architecture, ARCHITECTURES, RUN_METRICS } from '../lib/registry'
import type { Hardware, Run } from '../lib/types'

export const spread = (s: ReturnType<typeof summarize>, digits = 2) => !s ? '–' : `${s.mean.toFixed(digits)}${s.sd === null ? '' : ` ± ${s.sd.toFixed(digits)}`}`

export function groupColumns(hardware: Hardware[]): Column<Group>[] {
  const of = (g: Group, get: (r: Run) => number | null) => summarize(g.runs.map(get))
  const accuracy = (g: Group) => of(g, r => r.best?.accuracy ?? null), loss = (g: Group) => of(g, r => r.best?.loss ?? null)
  // Estimates only: a tool result belongs in the hardware page, with its stage.
  const luts = (g: Group) => summarize(hardware.filter(h => h.stage === 'estimated' && g.runs.some(r => r.id === h.run)).map(h => h.luts))
  return [
    { key: 'model', label: 'Model', sort: g => `${g.model} ${String(g.members).padStart(4, '0')}`, cell: g => <span className="model"><Glyph total={g.members} color={architecture(g.architecture).color} /><b>{g.model}</b></span> },
    { key: 'members', label: 'Members', number: true, sort: g => g.members, cell: g => g.members },
    { key: 'n', label: 'Seeds', number: true, sort: g => g.runs.length, cell: g => g.runs.length },
    { key: 'accuracy', label: 'Accuracy, mean ± SD (%)', number: true, sort: g => accuracy(g)?.mean ?? null, cell: g => spread(accuracy(g)) },
    { key: 'range', label: 'Lowest to highest', number: true, cell: g => { const s = accuracy(g); return s && s.n > 1 ? `${s.min.toFixed(2)} to ${s.max.toFixed(2)}` : '–' } },
    { key: 'loss', label: 'Loss, mean ± SD', number: true, sort: g => loss(g)?.mean ?? null, cell: g => spread(loss(g), 4) },
    { key: 'time', label: 'Mean time', number: true, sort: g => of(g, r => r.seconds)?.mean ?? null, cell: g => duration(of(g, r => r.seconds)?.mean) },
    { key: 'parameters', label: 'Parameters', number: true, sort: g => g.runs[0].parameters, cell: g => count(g.runs[0].parameters) },
    { key: 'luts', label: 'Estimated LUTs', number: true, sort: g => luts(g)?.mean ?? null, cell: g => count(luts(g)?.mean) },
  ]
}

export function Models() {
  const { runs, index, hardware, smoke } = useLab()
  const [params, setParams] = useSearchParams()
  const all = useMemo(() => cohorts(runs), [runs])
  const cohort = all.find(c => c.key === params.get('group')) ?? all[0]
  const [second, setSecond] = useState('time'), [field, setField] = useState<CurveKey>('val_accuracy')
  const { used, repeats, unfinished } = useMemo(() => independent(cohort?.runs ?? []), [cohort])
  const withCurves = useMemo(() => cohort?.runs.filter(r => r.status !== 'complete' || used.includes(r)) ?? [], [cohort, used])
  const { curves } = useCurves(withCurves)
  const names = useMemo(() => modelNames(cohort?.runs ?? []), [cohort])
  const steps = (index.seeds.sizes[cohort?.key ?? '']?.comparisons ?? []).map(c => ({ ...c, name: `${names.get(c.group.slice(c.group.lastIndexOf('|') + 1)) ?? c.group}: ${c.members} − ${c.against} member${c.against > 1 ? 's' : ''}` }))
  const absent = Object.entries(ARCHITECTURES).filter(([key]) => !used.some(r => r.architectures.includes(key))).map(([, a]) => a.label)
  const lead = 'Each group holds runs with the same rows and budget. Runs from different groups are never put in one chart.'
  if (!cohort) return <Page title="Model comparison" lead={lead}><Empty title="No full-length runs yet"><p>Results appear here as soon as a run finishes.</p></Empty></Page>
  const notes = [unfinished && `${unfinished} unfinished run${unfinished > 1 ? 's' : ''} not included`, repeats && `${repeats} repeat${repeats > 1 ? 's' : ''} of the same seed not counted`,
    absent.length && `no finished ${absent.join(' or ')} run in this group`].filter(Boolean).join(', ')
  return (
    <Page title="Model comparison" lead={lead} actions={
      <Select label="Comparable group" value={cohort.key} onChange={v => setParams(p => { p.set('group', v); return p }, { replace: true })}
        options={all.map(c => ({ value: c.key, label: `${c.label} (${c.runs.length} run${c.runs.length === 1 ? '' : 's'})` }))} />}>
      <div className="bento">
        {used.length ? <>
          <div className="panel span-7"><BySize runs={used} metric={RUN_METRICS[0]} height={330} note={<>Dots are seeds, lines join means, whiskers are ±1 SD. {notes && `${notes[0].toUpperCase()}${notes.slice(1)}.`}</>} /></div>
          <div className="panel span-5">
            <BySize runs={used} metric={RUN_METRICS.find(m => m.key === second)!} height={282} note="Same runs" />
            <div style={{ marginTop: 12 }}><Segmented label="Second metric" value={second} onChange={setSecond} options={RUN_METRICS.slice(1).map(m => ({ value: m.key, label: m.label.replace('Validation ', '').replace('Trainable ', '').replace('Training ', '').replace(/^./, c => c.toUpperCase()) }))} /></div>
          </div>
        </> : <Panel><Empty title="No finished run in this group yet"><p>The curves below update while training.</p></Empty></Panel>}
        <div className="panel span-12">
          <LearningCurves runs={withCurves} curves={curves} field={field} height={300} note="One line per run, darker for larger ensembles" />
          <div style={{ marginTop: 12 }}><Segmented label="Curve" value={field} onChange={setField} options={(['val_accuracy', 'val_loss', 'train_loss'] as CurveKey[]).map(k => ({ value: k, label: CURVES[k].label }))} /></div>
        </div>
        {used.length > 0 && <Panel title="Results by model and size" note={<><RoleTag role="validation" /> The best epoch is chosen on these same rows, so values are slightly optimistic.</>}>
          <DataTable label="Results by model and size" columns={groupColumns(hardware)} items={groups(used)} id={g => `${g.variant}${g.members}`} initial={{ key: 'model', descending: false }} />
          {used.some(r => r.members) && !groups(used).some(g => g.runs.length > 1) && <p className="note" style={{ marginTop: 10 }}>A standard deviation needs at least two seeds.</p>}
        </Panel>}
        {steps.length > 0 && <Panel title="Does a larger ensemble help?" note={<><RoleTag role="validation" /> Each size against the next smaller one, paired by training seed.</>}><SeedTable label="Comparisons of ensemble sizes" rows={steps} /></Panel>}
        <Panel title="Archived by the original authors" note={<><RoleTag role="authors" /> For orientation only. Their test split, longer training and other checkpoint rule make these not comparable.</>}>
          <div className="table-wrap"><table aria-label="Archived scores">
            <thead><tr><th>Architecture</th><th>Model</th>{archiveSizes(index.archive).map(s => <th key={s} className="num">n={s}</th>)}</tr></thead>
            <tbody>{[...new Set(index.archive.map(a => a.model))].map(m => (
              <tr key={m}><td><ArchitectureTag name={index.archive.find(a => a.model === m)!.architecture} /></td><td>{m}</td>
                {archiveSizes(index.archive).map(s => <td key={s} className="num">{decimal(index.archive.find(a => a.model === m && a.members === s)?.accuracy)}{index.archive.some(a => a.model === m && a.members === s) && '%'}</td>)}</tr>))}</tbody>
          </table></div>
        </Panel>
        {smoke && cohort.smoke && <p className="note span-12">This group holds smoke tests.</p>}
      </div>
    </Page>
  )
}
const archiveSizes = (a: { members: number }[]) => [...new Set(a.map(x => x.members))].sort((x, y) => x - y)
