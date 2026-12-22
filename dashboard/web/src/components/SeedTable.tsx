/** Differences paired by training seed. The numbers and their reading come from src/lutens/stats.py. */
import { READINGS } from '../lib/registry'
import type { SeedComparison } from '../lib/types'
import { decimal } from '../lib/format'

const signed = (v: number) => `${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(2)}`

export function ReadingTag({ reading }: { reading: string }) {
  const r = READINGS[reading] ?? { label: reading, tone: 'idle', hint: '' }
  return <span className={`pill pill-${r.tone}`} style={{ paddingLeft: 10 }} title={r.hint}>{r.label}</span>
}

export function SeedTable({ rows, label }: { rows: (SeedComparison & { name: string })[]; label: string }) {
  return (
    <div className="table-wrap"><table aria-label={label}>
      <thead><tr><th>Comparison</th><th className="num">Seeds</th><th className="num">Difference (points)</th><th className="num">95% interval</th>
        <th className="num" title="Hedges' g for paired seeds">Effect size</th><th className="num" title="Exact sign-flip test, two-sided, adjusted with Holm for all comparisons of this group">Exact p, adjusted</th><th>Reading</th></tr></thead>
      <tbody>{rows.map(c => (
        <tr key={c.name}><td>{c.name}</td><td className="num" title={c.seeds.join(', ')}>{c.n}</td><td className="num">{signed(c.mean)}</td>
          <td className="num">{c.low === null || c.high === null ? '–' : `${signed(c.low)} to ${signed(c.high)}`}</td>
          <td className="num">{decimal(c.effect)}</td><td className="num">{decimal(c.p_adjusted, 3)}</td><td><ReadingTag reading={c.reading} /></td></tr>))}</tbody>
    </table></div>
  )
}
