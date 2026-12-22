import { Check, Copy } from 'lucide-react'
import { useState } from 'react'

/** The dashboard never runs a command. It only hands it over. */
export function CopyButton({ text, label }: { text: string; label: string }) {
  const [state, set] = useState<'idle' | 'done' | 'failed'>('idle')
  const copy = async () => {
    try { await navigator.clipboard.writeText(text); set('done') } catch { set('failed') }
    setTimeout(() => set('idle'), 1800)
  }
  const title = state === 'done' ? 'Copied' : state === 'failed' ? 'The browser refused. Select the text instead.' : label
  return <button type="button" className="icon-button" title={title} aria-label={title} onClick={() => void copy()}>{state === 'done' ? <Check size={15} /> : <Copy size={15} />}</button>
}

export const Command = ({ text, label }: { text: string; label: string }) => (
  <div className="command"><code>{text}</code><CopyButton text={text} label={label} /></div>
)
