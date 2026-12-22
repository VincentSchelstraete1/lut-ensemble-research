import type { EChartsCoreOption } from 'echarts/core'
import { ChartSpline, Download, Table2 } from 'lucide-react'
import { useEffect, useRef, useState, type ReactNode } from 'react'
import { toCsv, type Table } from '../lib/analysis'
import { save, savePng } from '../lib/download'
import { chartSvg, createChart } from '../lib/echarts'

export function Chart({ option, height, label }: { option: EChartsCoreOption; height: number; label: string }) {
  const el = useRef<HTMLDivElement>(null)
  const chart = useRef<ReturnType<typeof createChart>>(null)
  useEffect(() => {
    const c = createChart(el.current!)
    chart.current = c
    const watch = new ResizeObserver(() => c.resize())
    watch.observe(el.current!)
    return () => { watch.disconnect(); c.dispose() }
  }, [])
  useEffect(() => { chart.current?.setOption(option, { notMerge: true }) }, [option])
  return <div ref={el} className="chart" style={{ height }} role="img" aria-label={label} />
}

export interface FigureProps {
  /** Also the name of exported files. */
  name: string
  title: string
  note?: ReactNode
  option: EChartsCoreOption
  /** The same numbers as text. Used for the table view and the CSV file. */
  table: Table
  height?: number
  /** Size of exported plots, in points. */
  exportSize?: [number, number]
  /** Marks the exported files, because the page around them is lost. */
  smoke?: boolean
}

/** A chart that can always be read as a table and saved as SVG, PNG or CSV. */
export function Figure({ name, title, note, option, table, height = 300, exportSize = [640, 400], smoke }: FigureProps) {
  const [asTable, setAsTable] = useState(false), [open, setOpen] = useState(false)
  const box = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!open) return
    const close = (e: Event) => {
      if (e instanceof KeyboardEvent ? e.key === 'Escape' : !box.current?.contains(e.target as Node)) setOpen(false)
    }
    document.addEventListener('pointerdown', close)
    document.addEventListener('keydown', close)
    return () => { document.removeEventListener('pointerdown', close); document.removeEventListener('keydown', close) }
  }, [open])
  const svg = () => chartSvg(option, ...exportSize, smoke ? 'smoke test, not a result' : undefined)
  const file = `${smoke ? 'smoke-' : ''}${name}`
  const files: [string, () => void][] = [
    ['SVG, for papers', () => save(`${file}.svg`, svg(), 'image/svg+xml')],
    ['PNG, 4× size', () => void savePng(`${file}.png`, svg(), ...exportSize)],
    ['CSV, the numbers', () => save(`${file}.csv`, toCsv(table), 'text/csv')],
  ]
  return (
    <figure className="figure">
      <figcaption className="panel-head">
        <div><h2>{title}</h2>{note && <p className="note">{note}</p>}</div>
        <div className="panel-actions">
          <button type="button" className="icon-button" aria-pressed={asTable} title={asTable ? 'Show chart' : 'Show as table'}
            aria-label={asTable ? 'Show chart' : 'Show as table'} onClick={() => setAsTable(!asTable)}>
            {asTable ? <ChartSpline size={17} /> : <Table2 size={17} />}
          </button>
          <div className="menu" ref={box}>
            <button type="button" className="icon-button" aria-expanded={open} title="Export" aria-label={`Export ${title}`} onClick={() => setOpen(!open)}><Download size={17} /></button>
            {open && <div className="menu-list">{files.map(([label, run]) => <button key={label} type="button" onClick={() => { run(); setOpen(false) }}>{label}</button>)}</div>}
          </div>
        </div>
      </figcaption>
      {asTable ? <PlainTable table={table} height={height} /> : <Chart option={option} height={height} label={`${title}. The table view has the same numbers.`} />}
    </figure>
  )
}

export function PlainTable({ table, height }: { table: Table; height?: number }) {
  return (
    <div className="table-wrap" style={height ? { maxHeight: height } : undefined} tabIndex={0}>
      <table>
        <thead><tr>{table.columns.map(c => <th key={c}>{c}</th>)}</tr></thead>
        <tbody>{table.rows.map((r, i) => <tr key={i}>{r.map((v, j) => (
          <td key={j} className={typeof v === 'number' ? 'num' : ''}>{v === null ? '–' : typeof v === 'number' && !Number.isInteger(v) ? Number(v.toPrecision(6)) : v}</td>))}</tr>)}</tbody>
      </table>
    </div>
  )
}
