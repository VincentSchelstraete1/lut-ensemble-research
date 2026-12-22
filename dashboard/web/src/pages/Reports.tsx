import { Download } from 'lucide-react'
import { useMemo, useState } from 'react'
import { BySize, LearningCurves, PruningCurve, Tradeoff } from '../components/figures'
import { DataTable } from '../components/DataTable'
import { DataFacts, ProvenanceFacts, TrainingFacts } from '../components/RunRecord'
import { ShowSmoke } from '../components/ShowSmoke'
import { Empty, Page, Panel, Segmented, Select, SmokeTag } from '../components/ui'
import { cohorts, groups, independent, sortBy, toCsv, type Table } from '../lib/analysis'
import { useCurves, useLab } from '../lib/data'
import { save } from '../lib/download'
import { short } from '../lib/format'
import { HARDWARE_METRICS, RUN_METRICS } from '../lib/registry'
import type { Run } from '../lib/types'
import { experimentName } from './Pruning'
import { groupColumns } from './Models'

const SIZES: Record<string, [string, [number, number]]> = { column: ['One column', [360, 260]], page: ['Full width', [720, 380]], slide: ['Slide', [960, 540]] }

/** Every run with what is needed to interpret it. Unknown values stay empty. */
export function runTable(runs: Run[]): Table {
  return {
    columns: ['run', 'status', 'smoke', 'model', 'architecture', 'layout', 'members', 'seed', 'epochs_planned', 'epochs_done', 'best_epoch', 'validation_accuracy_pct', 'validation_accuracy_is_final',
      'validation_loss', 'validation_rows', 'training_rows', 'seconds', 'parameters', 'dataset', 'dataset_sha256', 'split_protocol', 'comparable_group', 'aggregation', 'member_output_bits', 'commit', 'uncommitted_changes', 'device', 'checkpoint_sha256'],
    rows: runs.map(r => [r.id, r.status, String(r.smoke), r.model, r.architectures.join('+'), r.layout, r.members, r.seed, r.epochs_planned, r.epochs_done, r.best?.epoch ?? null, r.best?.accuracy ?? null, r.best ? String(r.best.final) : null,
      r.best?.loss ?? null, r.rows.checkpoint?.n ?? null, r.rows.train?.n ?? null, r.seconds, r.parameters, r.dataset, r.dataset_hash, r.protocol, r.cohort, (r.training.aggregation as string) ?? null, (r.spec.shared_output_bitwidth as number) ?? null,
      (r.provenance.commit as string) ?? null, r.provenance.dirty === undefined ? null : String(r.provenance.dirty), (r.provenance.device as string) ?? null, r.checkpoint_sha256]),
  }
}

export function Reports() {
  const { runs, pruning, hardware, index } = useLab()
  const all = useMemo(() => cohorts(runs), [runs])
  const [key, setKey] = useState(''), [size, setSize] = useState('page'), [chosen, setChosen] = useState('')
  const cohort = all.find(c => c.key === key) ?? all[0]
  const used = useMemo(() => independent(cohort?.runs ?? []).used, [cohort])
  const { curves } = useCurves(used)
  const experiments = sortBy(pruning.filter(p => !p.withheld && p.explored && p.pool.length > 1), p => p.updated_at, true)
  const experiment = experiments.find(p => p.id === chosen) ?? experiments[0]
  const circuits = hardware.filter(h => h.origin === 'experiment' && h.accuracy_role === 'validation' && h.smoke === !!cohort?.smoke && used.some(r => r.id === h.run))
  const exportSize = SIZES[size][1], sample = used[0]
  const caption = cohort && `Validation rows (n = ${sample?.rows.checkpoint?.n?.toLocaleString('en-US') ?? '?'}), split ${[...new Set(used.map(r => r.protocol))].join(', ')}, ${cohort.label}. Seeds ${[...new Set(used.map(r => r.seed))].sort().join(', ')}.`
  if (!cohort) return <Page title="Reports"><Empty title="Nothing to report yet"><p>Figures and tables appear once a run has finished.</p></Empty></Page>
  return (
    <Page title="Reports" lead="Figures and tables with the facts needed to cite them. Every figure exports as SVG, PNG and CSV." actions={<>
      <Select label="Comparable group" value={cohort.key} onChange={setKey} options={all.map(c => ({ value: c.key, label: c.label }))} />
      <Segmented label="Export size" value={size} onChange={setSize} options={Object.entries(SIZES).map(([value, [label]]) => ({ value, label }))} /></>}>
      <div className="bento">
        {used.length ? <>
          <div className="panel span-6"><BySize runs={used} metric={RUN_METRICS[0]} exportSize={exportSize} note={caption} /></div>
          <div className="panel span-6"><LearningCurves runs={used} curves={curves} field="val_accuracy" exportSize={exportSize} note={caption} /></div>
          {circuits.length > 0 && <div className="panel span-6"><Tradeoff items={circuits} metric={HARDWARE_METRICS[0]} log={false} limit={null} height={300} exportSize={exportSize} note={`${caption} LUTs by stage as marked.`} /></div>}
        </> : <Panel><Empty title="No finished run in this group" /></Panel>}
        {experiment ? <div className={`panel span-${used.length && circuits.length ? 6 : 12}`}>
          <PruningCurve experiment={experiment} all={pruning} runs={runs} role="explore" exportSize={exportSize} note={<>{experiment.labels.join(' + ')}, explore rows (n = {experiment.explore_rows?.toLocaleString('en-US')}). {experiment.smoke && <SmokeTag />}</>} />
          {experiments.length > 1 && <Select label="Pruning experiment" value={experiment.id} onChange={setChosen} options={experiments.map(p => ({ value: p.id, label: experimentName(p) }))} />}
        </div> : <Panel span={used.length && circuits.length ? 6 : 12}><Empty title="No pruning figure yet" action={<ShowSmoke found={index.pruning.filter(p => p.smoke).length} />}><p>It appears after the first explored full-length ensemble.</p></Empty></Panel>}
        {used.length > 0 && <Panel title="Comparison table" note={caption}><DataTable label="Comparison table" columns={groupColumns(hardware)} items={groups(used)} id={g => `${g.variant}${g.members}`} /></Panel>}
        <Panel title="All runs as data" note={`${runs.length} runs with configuration, split and checkpoint hashes. Smoke tests are marked.`} actions={
          <button type="button" className="button" onClick={() => save('lutens-runs.csv', toCsv(runTable(runs)), 'text/csv')}><Download size={15} aria-hidden />Download CSV</button>}>
          <p className="note">Shared by this group: {[...new Set(used.map(r => short(r.provenance.commit as string, 8)))].length} code version(s), {[...new Set(used.map(r => r.provenance.device as string))].join(', ') || 'no finished run'}.{used.some(r => r.provenance.dirty) && ' Some runs had uncommitted changes.'}</p>
        </Panel>
        {sample && <>
          <Panel title="Training setup" span={4} note={`As recorded in ${sample.folder}`}><TrainingFacts run={sample} /></Panel>
          <Panel title="Data" span={4}><DataFacts run={sample} /></Panel>
          <Panel title="Provenance" span={4}><ProvenanceFacts run={sample} /></Panel>
        </>}
      </div>
    </Page>
  )
}
