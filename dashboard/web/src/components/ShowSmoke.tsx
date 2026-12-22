import { useLab } from '../lib/data'

/** Offer the smoke tests where a page would otherwise be empty. */
export function ShowSmoke({ found }: { found: number }) {
  const { smoke, setSmoke } = useLab()
  if (smoke || !found) return null
  return <button type="button" className="button" onClick={() => setSmoke(true)}>Preview with {found} smoke test{found > 1 ? 's' : ''}</button>
}
