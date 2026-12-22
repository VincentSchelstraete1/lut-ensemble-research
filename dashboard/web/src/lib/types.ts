/** Shapes sent by dashboard/server. `null` always means "not known", never zero. */
export type Num = number | null

export type Status = 'complete' | 'running' | 'stalled' | 'unreadable' | 'unknown' | (string & {})

export interface Best { epoch: Num; accuracy: Num; accuracy_argmax: Num; loss: Num; rows: Num; final: boolean }
export interface Cycle {
  stop: number; best_epoch: number; best_accuracy: number; loss_at_best: Num; val_loss_end: Num; train_loss_end: Num
}
export interface Epoch {
  epoch: number; train_loss: Num; val_loss: Num; val_accuracy: Num; val_accuracy_argmax: Num; ties: Num; rows: Num
  seconds: Num; lr: Num
}
export interface UnreadableRun {
  id: string; source: string; folder: string; path: string; problems: string[]; status: 'unreadable'; smoke: boolean
}
export interface Run {
  id: string; source: string; folder: string; path: string; problems: string[]; status: Status; smoke: boolean
  legacy: boolean; model: string; layout: string; members: number; seed: number; architectures: string[]
  spec: Record<string, unknown>; variant: string; training: Record<string, unknown>; protocol: string | null
  dataset: string | null; dataset_hash: string | null; rows: Record<string, { n: number; sha256: string }>
  cohort: string; epochs_done: number; epochs_planned: Num; best: Best | null; latest: Epoch | null; cycles: Cycle[]
  seconds: Num; cpu_seconds: Num; seconds_per_epoch: Num; parameters: Num; eta_seconds: Num; updated_at: number
  checkpoints: { name: string; bytes: number }[]; checkpoint_sha256: string | null
  provenance: Record<string, unknown>
}

export interface Scores { accuracy: Num; accuracy_argmax: Num; loss: Num; macro_auc: Num }
export interface PruningResult {
  selector: string; seed: Num; keep: number; members: number[]; select: Scores | null; explore: Scores | null; luts: Num
}
export interface PoolMember { architecture: string | null; model: string | null; index: number; seed: Num; luts: Num }
export interface PruningExperiment {
  id: string; source: string; folder: string; path: string; smoke: boolean; withheld: boolean; explored: boolean
  problems: string[]; updated_at: number; provenance: Record<string, unknown>; protocol: string | null; combiner: string
  select_role: string; explore_rows: Num; checkpoints: string[]; labels: string[]; pool: PoolMember[]
  results: PruningResult[]; runs: string[]; contribution: { member: number; solo: Num; loss_without: Num }[]
}

export type Stage = 'estimated' | 'synthesized' | 'placed_and_routed'
export interface Hardware {
  id: string; source: string; file: string; stage: Stage; scope: string | null; method: string | null
  part: string | null; clock_period_ns: Num; components: Record<string, Num>; verified: boolean; notes: string[]
  origin: 'experiment' | 'reference'; run: string | null; experiment: string | null; members: Num
  architecture: string | null; label: string; smoke: boolean; accuracy: Num
  accuracy_role: 'validation' | 'explore' | null; luts: Num; flip_flops: Num; dsps: Num; brams: Num
  latency_cycles: Num; latency_ns: Num; fmax_mhz: Num; throughput_per_s: Num
}

export interface PlanItem {
  model: string; members: number; seed: number; epochs: number; smoke: boolean; run: string | null
  status: Status | 'planned'
}
export interface Plan {
  id: string; source: string; name: string; items: PlanItem[]; started: boolean; updated_at: Num
}
export interface ArchiveScore { model: string; architecture: string; members: number; accuracy: number; file: string }

export interface Index {
  sources: { name: string; path: string; exists: boolean }[]
  runs: (Run | UnreadableRun)[]
  pruning: PruningExperiment[]
  hardware: Hardware[]
  plans: Plan[]
  archive: ArchiveScore[]
  baselines: { name: string; architecture: string; file: string }[]
  budget: { epochs: number; rule: string | null; file: string } | null
  milestones: { title: string; value: number; total: number; detail: string }[]
  problems: { file: string; message: string }[]
}
