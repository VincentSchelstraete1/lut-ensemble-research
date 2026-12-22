# Plans

A plan lists runs for `lutens queue`: every combination of configs, members and seeds.

```yaml
out: runs/baseline                       # one folder and one .log per run
configs: [configs/neuralut/xs.yml]
members: [1, 4, 8, 16]
seeds: [1101, 1102, 1103]
epochs: 100
```

Say why, before the runs start. Any text is allowed, and the planner page of the dashboard shows it:

```yaml
question: "Does a second architecture add anything at equal cost?"
hypothesis: "..."
decision: "Which result would support it, and which would not?"
```

Optional: `layout`, `aggregation`, `snapshot_every` and `smoke`, as in `lutens train --help`.
