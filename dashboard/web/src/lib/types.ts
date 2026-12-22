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
  provenance: Record<string, unknown>; resumed: number; error: string | null
  /** Set for fine-tuning: the trained checkpoint and the members kept from it. */
  start?: { checkpoint_sha256: string; trained_members: number; trained_epochs: number; kept_members: number[]; selector: string; label: string } | null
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
  /** Joins the experiments of one ensemble trained with several seeds. Absent if the pool has no single seed. */
  seed_group?: string
}

export type Stage = 'estimated' | 'synthesized' | 'placed_and_routed'
export interface Hardware {
  id: string; source: string; file: string; stage: Stage; scope: string | null; method: string | null
  part: string | null; clock_period_ns: Num; verified: boolean; notes: string[]; excludes: string[]
  /** Parts explain a circuit. They are never compared with circuits, and measured parts need not add up. */
  components: Record<string, Num>; component_flip_flops: Record<string, Num>
  member_costs: { position: number; architecture: string | null; luts: Num; flip_flops: Num }[]
  /** Equal for every record of the same trained weights and kept members. */
  circuit_key: string | null; architectures: string[]; chosen_by: string[]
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
/** Written by `lutens analyze`, always on selection rows. Percent, except loss and correlation. */
export interface MemberAnalysis {
  accuracy: number; loss: number; tied_rows: number; recall: number[]; confusion: number[][]
  accuracy_without: Num; loss_without: Num
}
export interface Analysis {
  id: string; source: string; folder: string; path: string; smoke: boolean; rows: number; protocol: string
  classes: string[]; labels: string[]; checkpoints: string[]; pool: PoolMember[]; members: MemberAnalysis[]
  pairs: { agreement: Num[][]; error_correlation: Num[][]; rescue: Num[][] }
  ensemble: {
    accuracy: number; loss: number; recall: number[]; confusion: number[][]; mean_member: number; best_member: number
    any_member: number; missed: number; mean_agreement: Num; mean_error_correlation: Num
  }
  estimated_circuit_luts: Num; updated_at: number; provenance: Record<string, unknown>
}

/** Means over training seeds, calculated by src/lutens/stats.py. */
export interface Spread { n: number; mean: number; sd: Num; low: Num; high: Num }
export interface SeedComparison extends Spread {
  group: string; seeds: number[]; wins: number; p: Num; p_adjusted: Num; smallest_p: Num; effect: Num; reading: string
}
export interface Seeds {
  pruning: {
    summaries: (Spread & { group: string; method: string; keep: number; seeds: number[]; retention: Spread | null; luts_saved: Spread | null })[]
    comparisons: (SeedComparison & { method: string; keep: number; against: string })[]
  }
  /** Per comparable group of runs. `group` is `model|variant`. */
  sizes: Record<string, {
    summaries: (Spread & { group: string; members: number; seeds: number[] })[]
    comparisons: (SeedComparison & { members: number; against: number })[]
  }>
}

export interface PlannedRun {
  name: string; model: string; architecture: string | null; members: number; seed: number; run: string | null
  /** `elsewhere` is the status of an equal run in another folder. */
  status: Status | 'planned' | 'blocked'; elsewhere: Status | null; epochs_done: number; resumed: number
  dirty: boolean | null; commit: string | null; steps: { analyzed: boolean; selected: boolean; explored: boolean } | null
  command: string; next: string | null
}
export interface ExperimentPlan {
  id: string; file: string; out: string; epochs: number; smoke: boolean; layout: string; aggregation: string
  question: string | null; hypothesis: string | null; decision: string | null; items: PlannedRun[]
}
export interface ArchiveScore { model: string; architecture: string; members: number; accuracy: number; file: string }

export interface Index {
  sources: { name: string; path: string; exists: boolean }[]
  runs: (Run | UnreadableRun)[]
  pruning: PruningExperiment[]
  hardware: Hardware[]
  plans: Plan[]
  analyses: Analysis[]
  planner: ExperimentPlan[]
  planner_note: string | null
  seeds: Seeds
  archive: ArchiveScore[]
  baselines: { name: string; architecture: string; file: string }[]
  budget: { epochs: number; rule: string | null; file: string } | null
  milestones: { title: string; value: number; total: number; detail: string }[]
  problems: { file: string; message: string }[]
}
