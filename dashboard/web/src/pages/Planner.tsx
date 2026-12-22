import { Check, Download } from 'lucide-react'
import { useMemo, useState } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Command, CopyButton } from '../components/Copy'
import { DataTable, type Column } from '../components/DataTable'
import { ArchitectureTag, Empty, Page, Panel, Progress, Segmented, SmokeTag, StatusPill } from '../components/ui'
import { useLab } from '../lib/data'
import { save } from '../lib/download'
import { short } from '../lib/format'
import { faults, fileName, isMissing, numbers, planYaml, progress, type Draft } from '../lib/planner'
import type { ExperimentPlan, PlannedRun } from '../lib/types'

const STEPS: [keyof NonNullable<PlannedRun['steps']>, string][] = [['analyzed', 'Members analyzed'], ['selected', 'Members chosen'], ['explored', 'Choice measured']]

const columns: Column<PlannedRun>[] = [
  { key: 'name', label: 'Run', sort: r => r.name, cell: r => r.run ? <Link to={`/experiments/${encodeURIComponent(r.run)}`}>{r.name}</Link> : r.name },
  { key: 'model', label: 'Model', sort: r => r.model, cell: r => <span className="nowrap"><ArchitectureTag name={r.architecture} /></span> },
  { key: 'members', label: 'Members', number: true, sort: r => r.members, cell: r => r.members },
  { key: 'seed', label: 'Seed', number: true, sort: r => r.seed, cell: r => r.seed },
  { key: 'status', label: 'Status', sort: r => (r.elsewhere ? `planned ${r.elsewhere}` : r.status), cell: r => <span className="nowrap"><StatusPill status={r.status} />{r.elsewhere && <small title="A run with the same model, layout, size, seed and budget exists in another folder. Its code version can differ."> {r.elsewhere === 'complete' ? 'finished' : 'training'} in another folder</small>}</span> },
  { key: 'after', label: 'After training', cell: r => r.steps ? <span className="steps">{STEPS.map(([k, label]) => <i key={k} className={r.steps![k] ? 'done' : ''} title={`${label}: ${r.steps![k] ? 'yes' : 'not yet'}`} role="img" aria-label={`${label}: ${r.steps![k] ? 'yes' : 'not yet'}`}>{r.steps![k] && <Check size={11} />}</i>)}</span> : '–' },
  { key: 'code', label: 'Code version', cell: r => r.commit ? <span className="nowrap"><code>{short(r.commit, 8)}</code>{r.dirty && <small title="The code had changes that no commit holds, so this run cannot be repeated exactly."> uncommitted changes</small>}{r.resumed > 0 && <small> continued {r.resumed}×</small>}</span> : '–' },
  { key: 'next', label: 'Next command', cell: r => {
    const text = r.next ?? (isMissing(r) ? r.command : null)
    return text ? <span className="next"><code title={text}>{text.split(' ').slice(0, 2).join(' ')} …</code><CopyButton text={text} label={`Copy: ${text}`} /></span> : '–'
  } },
]

export function Planner() {
  const { index } = useLab()
  const [params, setParams] = useSearchParams()
  const plans = index.planner, creating = params.get('plan') === 'new' || !plans.length
  const p = plans.find(x => x.id === params.get('plan')) ?? plans[0]
  return (
    <Page title="Planner" lead="Plans are files in plans/. This page reads them, finds what is missing and writes commands for you to run. It starts nothing." actions={
      plans.length > 0 && <Segmented label="Plan" value={creating ? 'new' : p.id} onChange={v => setParams({ plan: v }, { replace: true })} options={[...plans.map(x => ({ value: x.id, label: x.id })), { value: 'new', label: 'New plan' }]} />}>
      {index.planner_note && <p className="banner banner-warn">{index.planner_note}</p>}
      {creating ? <NewPlan /> : <PlanView key={p.id} p={p} />}
    </Page>
  )
}

function PlanView({ p }: { p: ExperimentPlan }) {
  const [only, setOnly] = useState<'all' | 'missing'>('all')
  const s = progress(p), shown = only === 'missing' ? p.items.filter(isMissing) : p.items
  const unclean = p.items.filter(r => r.dirty).length, versions = new Set(p.items.flatMap(r => (r.commit ? [r.commit] : []))).size
  return (
    <div className="bento">
      <Panel title="Why" span={7} note={<>From <code>{p.file}</code>. Write these lines before the runs start.</>} actions={p.smoke && <SmokeTag />}>
        <dl className="why">{([['Question', p.question], ['Hypothesis', p.hypothesis], ['Decision rule', p.decision]] as const).map(([k, v]) => <div key={k}><dt>{k}</dt><dd className={v ? '' : 'none'}>{v ?? 'Not written in the plan'}</dd></div>)}</dl>
      </Panel>
      <div className="tile tint-lavender span-5">
        <span className="tile-label">Finished in this plan</span>
        <strong className="tile-value">{s.done} of {s.total} runs</strong>
        <Progress value={s.done} total={s.total} label="Finished runs" />
        <span className="tile-detail" style={{ marginTop: 8 }}>{s.missing} missing{s.started > 0 && `, ${s.started} started`}{s.elsewhere > 0 && `, ${s.elsewhere} exist in another folder`}</span>
        <span className="tile-detail">{p.epochs} epochs, {p.layout === 'hybrid' ? 'shared input and output' : 'plain network'}, trained on the {p.aggregation}</span>
        <span className="tile-detail">{versions === 0 ? 'No code version recorded yet' : `${versions} code version${versions > 1 ? 's' : ''}`}{unclean > 0 && `, ${unclean} run${unclean > 1 ? 's' : ''} with uncommitted changes`}</span>
      </div>
      <Panel title="Commands" note="Run them from the repository root. The queue skips finished runs of its own folder and continues stopped ones.">
        <Command text={`lutens queue ${p.file} --status`} label="Copy status command" />
        <Command text={`lutens queue ${p.file}`} label="Copy start command" />
        {s.elsewhere > 0 && <p className="note" style={{ marginTop: 10 }}>The queue does not know about runs in other folders, so it would train {s.elsewhere === 1 ? 'that one' : `those ${s.elsewhere}`} again. To skip them, start the missing runs one by one with the commands in the table.</p>}
      </Panel>
      <Panel title="Runs" note="An equal run in another folder has the same model, layout, size, seed and budget. Its code version can differ." actions={<Segmented label="Show" value={only} onChange={setOnly} options={[{ value: 'all', label: `All ${s.total}` }, { value: 'missing', label: `Missing ${s.missing}` }]} />}>
        {shown.length ? <DataTable label="Planned runs" columns={columns} items={shown} id={r => r.name} /> : <Empty title="Nothing is missing" />}
      </Panel>
    </div>
  )
}

const FIRST: Draft = { name: '', question: '', hypothesis: '', decision: '', configs: [], members: '1, 4, 8, 16', seeds: '1101, 1102, 1103', epochs: '', layout: 'hybrid', smoke: false }

function NewPlan() {
  const { index } = useLab()
  const [d, setD] = useState<Draft>(() => ({ ...FIRST, epochs: String(index.budget?.epochs ?? '') }))
  const set = <K extends keyof Draft>(k: K) => (v: Draft[K]) => setD(old => ({ ...old, [k]: v }))
  const wrong = faults(d), yaml = useMemo(() => (wrong.length ? null : planYaml(d)), [d, wrong.length])
  const file = `plans/${fileName(d.name)}.yml`, taken = index.planner.some(p => p.file === file)
  const runs = d.configs.length * (numbers(d.members)?.length ?? 0) * (numbers(d.seeds)?.length ?? 0)
  const text = (k: 'question' | 'hypothesis' | 'decision', label: string, hint: string) => (
    <label className="field wide"><span>{label}</span><textarea rows={2} value={d[k]} placeholder={hint} onChange={e => set(k)(e.target.value)} /></label>)
  return (
    <div className="bento">
      <Panel title="Describe the experiment" span={7} note="The text stays in this page until you save the file yourself.">
        <div className="form">
          <label className="field wide"><span>Name</span><input value={d.name} placeholder="polylut-sizes" onChange={e => set('name')(e.target.value)} /></label>
          {text('question', 'Question', 'What do you want to know?')}
          {text('hypothesis', 'Hypothesis', 'What do you expect, and why?')}
          {text('decision', 'Decision rule', 'Which result would support it, and which would not?')}
          <fieldset className="wide"><legend>Models</legend><div className="checks">{index.baselines.map(b => (
            <label key={b.file}><input type="checkbox" checked={d.configs.includes(b.file)} onChange={e => set('configs')(e.target.checked ? [...d.configs, b.file] : d.configs.filter(c => c !== b.file))} />{b.name}</label>))}</div></fieldset>
          <label className="field"><span>Ensemble sizes</span><input value={d.members} onChange={e => set('members')(e.target.value)} /></label>
          <label className="field"><span>Seeds</span><input value={d.seeds} onChange={e => set('seeds')(e.target.value)} /></label>
          <label className="field"><span>Epochs</span><input inputMode="numeric" value={d.epochs} onChange={e => set('epochs')(e.target.value)} /></label>
          <div className="field"><span>Layout</span><Segmented label="Layout" value={d.layout} onChange={set('layout')} options={[{ value: 'hybrid', label: 'Shared layers' }, { value: 'single', label: 'Plain network' }]} /></div>
          <div className="checks wide"><label><input type="checkbox" checked={d.smoke} onChange={e => { const on = e.target.checked; setD(old => ({ ...old, smoke: on, epochs: on ? '' : String(index.budget?.epochs ?? '') })) }} />Smoke test, on 2,048 training rows</label></div>
        </div>
      </Panel>
      <Panel title="Plan file" span={5} note={yaml ? `${runs} runs` : undefined} actions={yaml && <><CopyButton text={yaml} label="Copy plan" /><button type="button" className="button" onClick={() => save(`${fileName(d.name)}.yml`, yaml, 'text/yaml')}><Download size={15} aria-hidden />Download</button></>}>
        {yaml ? <>
          <pre className="yaml" aria-label="Plan file">{yaml}</pre>
          {taken && <p className="banner banner-warn" style={{ margin: '12px 0 0' }}>{file} exists already. Choose another name.</p>}
          {d.layout === 'single' && numbers(d.members)!.some(n => n !== 1) && <p className="banner banner-warn" style={{ margin: '12px 0 0' }}>A plain network has one member. Set the ensemble sizes to 1.</p>}
          <p className="note" style={{ margin: '14px 0 10px' }}>Save it as <code>{file}</code> and commit it, so that the runs record a clean code version. Then:</p>
          <Command text={`lutens queue ${file} --status`} label="Copy status command" />
          <Command text={`lutens queue ${file}`} label="Copy start command" />
          <p className="note" style={{ marginTop: 10 }}>The first command checks every run and starts nothing.</p>
        </> : <ul className="note" style={{ paddingLeft: 18 }}>{wrong.map(w => <li key={w}>{w}</li>)}</ul>}
      </Panel>
    </div>
  )
}
