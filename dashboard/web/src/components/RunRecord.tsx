/** Configuration, data and provenance of a run, exactly as recorded. */
import { count, NONE, short } from '../lib/format'
import type { Run } from '../lib/types'
import { Facts } from './ui'

const NAMES: Record<string, string> = {
  hidden_layers: 'Hidden layers', input_bitwidth: 'Input bits', hidden_bitwidth: 'Hidden bits', output_bitwidth: 'Common output bits',
  input_fanin: 'Input fan-in', hidden_fanin: 'Hidden fan-in', output_fanin: 'Output fan-in', shared_input_bitwidth: 'Shared input bits',
  shared_output_bitwidth: 'Member output bits', degree: 'Polynomial degree', layer_width: 'Width inside neurons', batch_size: 'Batch size',
  learning_rate: 'Learning rate', weight_decay: 'Weight decay', betas: 'Betas', period_epochs: 'Cycle length (epochs)', aggregation: 'Trained on',
  optimizer: 'Optimizer', schedule: 'Schedule', loss: 'Loss', shuffle_seed: 'Batch-order seed', snapshot_every: 'Snapshot every (epochs)', epochs: 'Epochs',
}
const show = (v: unknown): string => v === null || v === undefined ? NONE : Array.isArray(v) ? v.join(', ') : typeof v === 'object' ? Object.entries(v).map(([k, x]) => `${k} ${x}`).join(', ') : String(v)
const facts = (o: Record<string, unknown>, skip: string[] = []) =>
  Object.entries(o).filter(([k]) => !skip.includes(k)).map(([k, v]) => [NAMES[k] ?? k.replaceAll('_', ' '), show(v)] as [string, string])

export const ModelFacts = ({ run }: { run: Run }) => <Facts items={[['Layout', run.layout === 'hybrid' ? 'Shared input and output (AmigoLUT)' : 'Plain network'], ...facts(run.spec, ['architecture'])]} />
export const TrainingFacts = ({ run }: { run: Run }) => <Facts items={[['Seed', run.seed], ...facts(run.training)]} />
export const DataFacts = ({ run }: { run: Run }) => (
  <Facts items={[
    ['Dataset', run.dataset], ['Dataset hash', <code>{short(run.dataset_hash, 16)}</code>], ['Split protocol', run.protocol],
    ['Training rows', <>{count(run.rows.train?.n)} <code>{short(run.rows.train?.sha256)}</code></>],
    ['Validation rows', <>{count(run.rows.checkpoint?.n)} <code>{short(run.rows.checkpoint?.sha256)}</code></>],
    ['Final test', 'Not evaluated. The dashboard cannot read it.'],
  ]} />
)
export const ProvenanceFacts = ({ run }: { run: Run }) => {
  const p = run.provenance
  return <Facts items={[
    ['Commit', <><code>{short(p.commit as string, 12)}</code>{p.dirty === true ? ' with uncommitted changes' : p.dirty === false ? ' clean' : ''}</>],
    ['Program', run.legacy ? 'study.py' : 'lutens'], ['Device', `${show(p.device)}, ${show(p.threads)} threads`], ['Platform', show(p.platform)],
    ['Python', show(p.python).split(' ')[0]], ['Packages', show(p.versions)], ['Checkpoint rule', show(p.selection)],
    ['Continued after a stop', run.resumed ? `${run.resumed} time${run.resumed > 1 ? 's' : ''}` : 'No'],
    ['Checkpoint hash', <code>{short(run.checkpoint_sha256, 16)}</code>], ['Command', <code>{show(p.command)}</code>], ['Folder', <code>{run.path}</code>],
  ]} />
}
