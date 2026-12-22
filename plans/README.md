# Plans

A plan lists runs for `lutens queue`: every combination of configs, members and seeds.

```yaml
out: runs/baseline                       # one folder and one .log per run
configs: [configs/neuralut/xs.yml]
members: [1, 4, 8, 16]
seeds: [1101, 1102, 1103]
epochs: 100
```

Optional: `layout`, `aggregation`, `snapshot_every` and `smoke`, as in `lutens train --help`.
