import type { Num } from './types'

export const NONE = '–'
export const decimal = (v: Num | undefined, digits = 2) => (v === null || v === undefined ? NONE : v.toFixed(digits))
/** Correlations: a real minus sign, no minus before zero, and no leading zero where space is short. */
export const correlation = (v: number, tight = false) => {
  const s = Math.abs(v).toFixed(2), sign = v < 0 && Number(s) ? '−' : ''
  return sign + (tight ? (Number(s) ? s.replace(/^0/, '') : '0') : s)
}
export const percent = (v: Num | undefined) => (v === null || v === undefined ? NONE : `${v.toFixed(2)}%`)
export const count = (v: Num | undefined) => (v === null || v === undefined ? NONE : Math.round(v).toLocaleString('en-US'))

export function duration(seconds: Num | undefined): string {
  if (seconds === null || seconds === undefined) return NONE
  if (seconds < 59.5) return `${seconds < 10 ? seconds.toFixed(1) : Math.round(seconds)} s`
  const minutes = Math.round(seconds / 60)
  if (minutes < 60) return `${minutes} min`
  return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, '0')} min`
}

export function ago(timestamp: number, now = Date.now() / 1000): string {
  const s = Math.max(0, now - timestamp)
  if (s < 10) return 'just now'
  if (s < 90) return `${Math.round(s)} s ago`
  if (s < 5400) return `${Math.round(s / 60)} min ago`
  if (s < 129600) return `${Math.round(s / 3600)} h ago`
  return new Date(timestamp * 1000).toLocaleDateString('en-US', { month: 'short', day: 'numeric' })
}

export const dateTime = (timestamp: number) =>
  new Date(timestamp * 1000).toLocaleString('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hour12: false })
export const bytes = (n: number) => (n < 1e6 ? `${Math.round(n / 1e3)} KB` : `${(n / 1e6).toFixed(1)} MB`)
export const members = (n: Num) => (n === 1 ? '1 member' : `${n} members`)
export const short = (hash: string | null | undefined, n = 10) => (hash ? hash.slice(0, n) : NONE)
