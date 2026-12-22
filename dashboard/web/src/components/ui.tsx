import { Check, CircleDashed, CircleHelp, FlaskConical, LoaderCircle, TriangleAlert, type LucideIcon } from 'lucide-react'
import type { CSSProperties, ReactNode } from 'react'
import { members as membersText } from '../lib/format'
import { architecture, architectureOf } from '../lib/registry'
import type { Run, Status } from '../lib/types'

export function Page({ title, lead, actions, children }: { title: string; lead?: ReactNode; actions?: ReactNode; children: ReactNode }) {
  return (
    <div className="page">
      <header className="page-head">
        <div><h1>{title}</h1>{lead && <p>{lead}</p>}</div>
        {actions && <div className="page-actions">{actions}</div>}
      </header>
      {children}
    </div>
  )
}

type Span = 3 | 4 | 5 | 6 | 7 | 8 | 12
export function Panel({ title, note, span = 12, actions, className = '', children }: {
  title?: string; note?: ReactNode; span?: Span; actions?: ReactNode; className?: string; children: ReactNode
}) {
  return (
    <section className={`panel span-${span} ${className}`} aria-label={title}>
      {(title || actions) && (
        <div className="panel-head">
          <div>{title && <h2>{title}</h2>}{note && <p className="note">{note}</p>}</div>
          {actions && <div className="panel-actions">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  )
}

export function Tile({ label, value, detail, tint = 'white', span = 3, children }: {
  label: string; value: ReactNode; detail?: ReactNode; tint?: string; span?: Span; children?: ReactNode
}) {
  return (
    <div className={`tile tint-${tint} span-${span}`}>
      <span className="tile-label">{label}</span>
      <strong className="tile-value">{value}</strong>
      {detail && <span className="tile-detail">{detail}</span>}
      {children}
    </div>
  )
}

/** One cell per ensemble member. Filled cells are kept, open cells are pruned. */
export function Glyph({ total, kept, color, size = 'small' }: { total: number; kept?: number[]; color: string | string[]; size?: 'small' | 'large' }) {
  // Pools of several architectures pass one colour per member.
  const own = (i: number) => (typeof color === 'string' ? color : color[i])
  const columns = Math.ceil(Math.sqrt(total)), keep = kept && new Set(kept)
  const label = keep ? `${keep.size} of ${total} members kept` : membersText(total)
  return (
    <span className={`glyph glyph-${size}`} role="img" aria-label={label} title={label} style={{ '--n': columns } as CSSProperties}>
      {Array.from({ length: total }, (_, i) => (
        <i key={i} style={!keep || keep.has(i) ? { background: own(i) } : { boxShadow: `inset 0 0 0 1.5px ${own(i)}66` }} />
      ))}
    </span>
  )
}

export function ModelName({ run, name }: { run: Pick<Run, 'model' | 'members' | 'architectures' | 'smoke'>; name?: string }) {
  return (
    <span className="model">
      <Glyph total={run.members} color={architectureOf(run).color} />
      <span><b>{run.model}</b><small>{membersText(run.members)}{name && name !== run.model && `, ${name.slice(run.model.length).replace(/[()]/g, '').trim()}`}</small></span>
      {run.smoke && <SmokeTag />}
    </span>
  )
}

const STATUS: Record<string, { label: string; icon: LucideIcon; tone: string; hint: string }> = {
  complete: { label: 'Complete', icon: Check, tone: 'good', hint: 'Finished and recorded' },
  running: { label: 'Training', icon: LoaderCircle, tone: 'live', hint: 'Its log is still growing' },
  stalled: { label: 'Stopped?', icon: TriangleAlert, tone: 'warn', hint: 'Recorded as running, but the log has not grown for a while' },
  planned: { label: 'Planned', icon: CircleDashed, tone: 'idle', hint: 'In the study plan, not started' },
  failed: { label: 'Failed', icon: TriangleAlert, tone: 'warn', hint: 'Stopped with an error or by the user. Its last finished epoch is kept.' },
  blocked: { label: 'Blocked', icon: TriangleAlert, tone: 'warn', hint: 'Its folder holds a run with other settings' },
  unreadable: { label: 'Unreadable', icon: TriangleAlert, tone: 'warn', hint: 'The record could not be read' },
}
export function StatusPill({ status }: { status: Status | 'planned' }) {
  const s = STATUS[status] ?? { label: status, icon: CircleHelp, tone: 'idle', hint: 'Status as recorded' }
  return <span className={`pill pill-${s.tone}`} title={s.hint}><s.icon size={13} aria-hidden />{s.label}</span>
}

export const SmokeTag = () => (
  <span className="tag tag-smoke" title="Trained on 2,048 rows to test the pipeline. The accuracy means nothing."><FlaskConical size={11} aria-hidden />Smoke</span>
)

const ROLES: Record<string, [string, string]> = {
  validation: ['Validation', 'The checkpoint rows, also used to choose the best epoch, so slightly optimistic'],
  explore: ['Explore', 'Development rows that measure frozen pruning choices. Not a final test.'],
  selection: ['Selection', 'The rows on which members were chosen, so optimistic'],
  authors: ["Authors' test", 'Their split and their checkpoint choice. Not comparable with our numbers.'],
}
export function RoleTag({ role }: { role: keyof typeof ROLES }) {
  const [label, hint] = ROLES[role]
  return <span className={`tag tag-${role}`} title={hint}>{label}</span>
}

export function ArchitectureTag({ name }: { name: string | null }) {
  const a = architecture(name)
  return <span className="arch"><i style={{ background: a.color }} />{a.label}</span>
}

export function Empty({ title, children, action }: { title: string; children?: ReactNode; action?: ReactNode }) {
  return <div className="empty"><h3>{title}</h3>{children && <div>{children}</div>}{action}</div>
}

export function Progress({ value, total, color = 'var(--violet)', label }: { value: number; total: number; color?: string; label: string }) {
  const share = total ? Math.min(1, value / total) : 0
  return (
    <span className="progress" role="progressbar" aria-label={label} aria-valuenow={value} aria-valuemin={0} aria-valuemax={total}>
      <i style={{ width: `${share * 100}%`, background: color }} />
    </span>
  )
}

export function Segmented<T extends string>({ label, value, options, onChange }: {
  label: string; value: T; options: { value: T; label: string }[]; onChange: (v: T) => void
}) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map(o => <button key={o.value} type="button" aria-pressed={o.value === value} onClick={() => onChange(o.value)}>{o.label}</button>)}
    </div>
  )
}

export function Select({ label, value, options, onChange, all }: {
  label: string; value: string; options: { value: string; label: string }[]; onChange: (v: string) => void; all?: string
}) {
  return (
    <label className="select">
      <span>{label}</span>
      <select value={value} onChange={e => onChange(e.target.value)}>
        {all && <option value="">{all}</option>}
        {options.map(o => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
    </label>
  )
}

export function Facts({ items }: { items: [string, ReactNode][] }) {
  return <dl className="facts">{items.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v ?? '–'}</dd></div>)}</dl>
}
