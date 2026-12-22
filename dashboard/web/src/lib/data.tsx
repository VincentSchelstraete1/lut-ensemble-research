import { createContext, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { readable } from './analysis'
import type { Analysis, Epoch, Hardware, Index, PruningExperiment, Run } from './types'

const FAST = 5000, SLOW = 20000

/** Poll an address. The last good answer stays on screen if a request fails, and unchanged answers do not redraw. */
export function usePolled<T>(url: string | null, every: (value: T | null) => number) {
  const [state, set] = useState<{ value: T | null; error: string | null; at: number | null; url: string | null }>(
    { value: null, error: null, at: null, url: null })
  const pace = useRef(every)
  pace.current = every
  useEffect(() => {
    if (!url) return
    let stopped = false, text = '', value: T | null = null
    let timer: ReturnType<typeof setTimeout>
    const load = async () => {
      if (!document.hidden) {
        try {
          const r = await fetch(url)
          const body = await r.text()
          if (!r.ok) throw new Error(JSON.parse(body).error ?? `Error ${r.status}`)
          if (stopped) return
          if (body !== text) [text, value] = [body, JSON.parse(body) as T]
          set({ value, error: null, at: Date.now() / 1000, url })
        } catch (e) {
          if (stopped) return
          set(s => ({ ...s, error: e instanceof Error ? e.message : String(e) }))
        }
      }
      timer = setTimeout(load, pace.current(value))
    }
    void load()
    const wake = () => { if (!document.hidden) { clearTimeout(timer); void load() } }
    document.addEventListener('visibilitychange', wake)
    return () => { stopped = true; clearTimeout(timer); document.removeEventListener('visibilitychange', wake) }
  }, [url])
  return state
}

export interface Lab {
  index: Index
  /** Runs, experiments and hardware records after the smoke switch. */
  runs: Run[]
  pruning: PruningExperiment[]
  hardware: Hardware[]
  analyses: Analysis[]
  smoke: boolean
  setSmoke: (on: boolean) => void
  hiddenSmoke: number
  error: string | null
  at: number | null
}

const LabContext = createContext<Lab | null>(null)
export const useLab = () => {
  const lab = useContext(LabContext)
  if (!lab) throw new Error('useLab needs a LabProvider')
  return lab
}

const active = (i: Index | null) => i?.runs.some(r => r.status === 'running') ?? false

export function LabProvider({ children, waiting }: { children: ReactNode; waiting: (error: string | null) => ReactNode }) {
  const { value: index, error, at } = usePolled<Index>('/api/index', i => (active(i) ? FAST : SLOW))
  const [smoke, setSmokeState] = useState(() => localStorage.getItem('smoke') === 'on')
  const lab = useMemo(() => {
    if (!index) return null
    const all = readable(index), show = (x: { smoke: boolean }) => smoke || !x.smoke
    return {
      index, runs: all.filter(show), pruning: index.pruning.filter(show), hardware: index.hardware.filter(show),
      analyses: index.analyses.filter(show), smoke,
      hiddenSmoke: all.filter(r => r.smoke).length,
      setSmoke: (on: boolean) => { localStorage.setItem('smoke', on ? 'on' : 'off'); setSmokeState(on) },
    }
  }, [index, smoke])
  if (!lab) return <>{waiting(error)}</>
  return <LabContext.Provider value={{ ...lab, error, at }}>{children}</LabContext.Provider>
}

/** Per-epoch rows of some runs, refreshed while one of them is training. */
export function useCurves(runs: Run[]) {
  const ids = runs.map(r => r.id).sort()
  const url = ids.length ? `/api/curves?${ids.map(i => `id=${encodeURIComponent(i)}`).join('&')}` : null
  const live = runs.some(r => r.status === 'running')
  const { value, error } = usePolled<Record<string, Epoch[]>>(url, () => (live ? FAST : 60000))
  return { curves: ids.length ? value : null, error }
}
