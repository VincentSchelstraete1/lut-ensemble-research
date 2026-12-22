import { ArrowDown, ArrowUp } from 'lucide-react'
import { useState, type ReactNode } from 'react'
import { sortBy } from '../lib/analysis'
import type { Num } from '../lib/types'

export interface Column<T> {
  key: string
  label: string
  cell: (item: T) => ReactNode
  /** Needed to sort. Return null for unknown values, which always go last. */
  sort?: (item: T) => Num | string
  number?: boolean
}

export function DataTable<T>({ columns, items, id, initial, onOpen, label }: {
  columns: Column<T>[]; items: T[]; id: (item: T) => string; initial?: { key: string; descending: boolean }
  onOpen?: (item: T) => void; label: string
}) {
  const [order, setOrder] = useState(initial)
  const column = columns.find(c => c.key === order?.key)
  const sorted = column?.sort ? sortBy(items, column.sort, order!.descending) : items
  return (
    <div className="table-wrap">
      <table aria-label={label}>
        <thead>
          <tr>{columns.map(c => (
            <th key={c.key} className={c.number ? 'num' : ''} aria-sort={order?.key === c.key ? (order.descending ? 'descending' : 'ascending') : undefined}>
              {c.sort ? (
                <button type="button" onClick={() => setOrder({ key: c.key, descending: order?.key === c.key ? !order.descending : !!c.number })}>
                  {c.label}{order?.key === c.key && (order.descending ? <ArrowDown size={12} aria-hidden /> : <ArrowUp size={12} aria-hidden />)}
                </button>
              ) : c.label}
            </th>
          ))}</tr>
        </thead>
        <tbody>{sorted.map(item => (
          <tr key={id(item)} className={onOpen ? 'clickable' : ''} onClick={onOpen && (e => {
            // Links and boxes inside a row keep their own behaviour.
            if (!(e.target as HTMLElement).closest('a,button,input,label')) onOpen(item)
          })}>
            {columns.map(c => <td key={c.key} className={c.number ? 'num' : ''}>{c.cell(item)}</td>)}
          </tr>
        ))}</tbody>
      </table>
    </div>
  )
}
