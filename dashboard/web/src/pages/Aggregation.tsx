import { useMemo } from 'react'
import { Link } from 'react-router-dom'
import { ShowSmoke } from '../components/ShowSmoke'
import { Empty, Glyph, Page, Panel, RoleTag, SmokeTag } from '../components/ui'
import { strategies, summarize } from '../lib/analysis'
import { useLab } from '../lib/data'
import { count, decimal, percent } from '../lib/format'
import { architecture, COMBINERS, selector } from '../lib/registry'

export function Aggregation() {
  const { pruning, index, hardware } = useLab()
  const rows = useMemo(() => pruning.filter(p => p.explored && !p.withheld && p.pool.length > 1).flatMap(p => ['unpruned', ...strategies(p)].flatMap(s => {
    const sizes = [...new Set(p.results.filter(r => r.selector === s).map(r => r.keep))]
    // One line per strategy: half of the pool, or the closest size that was measured.
    const keep = s === 'unpruned' ? p.pool.length : sizes.sort((a, b) => Math.abs(a - p.pool.length / 2) - Math.abs(b - p.pool.length / 2))[0]
    const list = p.results.filter(r => r.selector === s && r.keep === keep && r.explore)
    return list.length ? [{ key: `${p.id}${s}`, p, s, keep, accuracy: summarize(list.map(r => r.explore!.accuracy)), loss: summarize(list.map(r => r.explore!.loss)), members: list[0].members, luts: summarize(list.map(r => r.luts)) }] : []
  })), [pruning])
  const measured = new Set(rows.map(r => r.p.combiner))
  const known = [...COMBINERS, ...[...measured].filter(c => !COMBINERS.some(k => k.key === c)).map(c => ({ key: c, label: c, note: 'Found in the experiments', ready: true }))]
  const overhead = hardware.filter(h => h.stage === 'estimated' && h.components.combiner !== undefined && h.components.combiner !== null)
  return (
    <Page title="Aggregation" lead="How member scores become one prediction, with and without pruning.">
      <div className="bento">
        {known.map((c, i) => (
          <div key={c.key} className={`method span-3 ${c.ready ? `tint-${['lavender', 'sage', 'sky', 'peach'][i % 4]}` : 'todo'}`}>
            <b>{c.label}</b><span className="tile-detail">{c.note}</span>
            <small>{measured.has(c.key) ? `${new Set(rows.filter(r => r.p.combiner === c.key).map(r => r.p.id)).size} experiment(s)` : 'No results'}</small>
          </div>
        ))}
        <Panel title="Results by method" span={8} note={<><RoleTag role="explore" /> The full ensemble, and each strategy at about half its size</>}>
          {rows.length ? <div className="table-wrap" style={{ maxHeight: 560 }}><table aria-label="Results by method">
            <thead><tr><th>Ensemble</th><th>Combined by</th><th>Members</th><th className="num">Accuracy</th><th className="num">Loss</th><th className="num">Est. LUTs</th></tr></thead>
            <tbody>{rows.map(r => <tr key={r.key}>
              <td><Link to={`/pruning?experiment=${encodeURIComponent(r.p.id)}`}>{r.p.labels.join(' + ') || r.p.folder}</Link> {r.p.smoke && <SmokeTag />}<br /><small>{r.p.folder}</small></td><td>{known.find(k => k.key === r.p.combiner)?.label}</td>
              <td><span className="model nowrap"><Glyph total={r.p.pool.length} kept={r.members} color={r.p.pool.map(m => architecture(m.architecture).color)} />{r.s === 'unpruned' ? 'All' : `${selector(r.s).label}, ${r.keep}`}</span></td>
              <td className="num">{percent(r.accuracy?.mean)}</td><td className="num">{decimal(r.loss?.mean, 4)}</td><td className="num">{count(r.luts?.mean)}</td></tr>)}</tbody>
          </table></div> : <Empty title="No explored full-length ensemble yet" action={<ShowSmoke found={index.pruning.filter(x => x.smoke).length} />}><p>Every <code>lutens explore</code> result appears here under the combiner it used.</p></Empty>}
        </Panel>
        <Panel title="Cost of combining" span={4} note="Estimated LUTs of the adder tree">
          {overhead.length ? <div className="table-wrap"><table aria-label="Combiner cost"><thead><tr><th>Circuit</th><th className="num">Combiner</th><th className="num">Share</th></tr></thead>
            <tbody>{overhead.map(h => <tr key={h.id}><td>{h.label}</td><td className="num">{count(h.components.combiner)}</td><td className="num">{h.luts ? percent(100 * h.components.combiner! / h.luts) : '–'}</td></tr>)}</tbody></table></div>
            : <p className="note">No cost record with components yet. See the Hardware page.</p>}
        </Panel>
        <Panel title="Adding a method">
          <p className="note">Register a combiner in <code>src/lutens/combine/</code> and pass <code>--combiner NAME</code> to <code>lutens select</code>. Its weights are fitted on the <code>combine</code> rows after members are chosen. Stacking without pruning is the full-ensemble line of the same experiment.</p>
        </Panel>
      </div>
    </Page>
  )
}
