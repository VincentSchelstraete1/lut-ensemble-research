# Using existing NeuraLUT results

Runs made with `examples/jet_substructure/study.py` work directly wherever `lutens` expects a run.
Leave them where they are. They are only read, never copied or changed.

```bash
lutens check --quiet /path/to/logic-nets/runs/cernbox-xs4-e300/xs4-1101
```

```bash
lutens select --run /path/to/logic-nets/runs/ROOT/xs4-1101 --keep 1 2 --out runs/experiments/xs4-1101
```

`check` verifies the checkpoint hash, loads the weights strictly, recomputes the checkpoint-role
metrics and compares them with the record. `--quiet` hides the numbers, which is useful before a
decision rule is fixed. A snapshot is used by naming the file: `.../xs4-1101/best-e0200.pt`.

`study.py` itself still reads only `runs/jsc_cernbox.h5` below the current directory. It ignores
`$LUTENS_JSC_CERNBOX`.

## What was checked (Apple M4 Pro, CPU, 4 threads)

| Check | Result |
|---|---|
| `study.py` run in this repository, smoke XS1, XS4, XS8, XS16, seed 1101 | `best.pt` files identical to the documented hashes |
| `lutens train` with the same settings | weights identical to those runs |
| Loss and checkpoint metrics of every epoch (XS4 smoke) | identical |
| Member scores against `pruning-members.npz` and `explore-members.npz` | identical |
| Explore metrics of every subset in `exploration.json` | identical |
| Accuracy, greedy, random and exhaustive selection against `members.py` | same subsets |
| Finished 300-epoch XS4 run and its 100- and 200-epoch snapshots | load, and reproduce the recorded metrics |

New checkpoint files have other hashes than old ones even with equal weights, because the stored
metadata differs. Compare weights and metrics, not files.

## What changes with protocol v2

| Role | v1 | v2 |
|---|---|---|
| train, checkpoint, explore, reserve, final_test | | same rows |
| pruning, 32,768 rows | choose members | split: `select` 16,384 and `combine` 16,384 |

- A v1 checkpoint is valid under v2, because its training and checkpoint rows are the same. The code
  compares the recorded row hashes before scoring anything.
- An old `selection.json` is not reused. It was made on all 32,768 pruning rows, including the
  `combine` half. Select again under v2, and do not mix v1 and v2 selections in one table.
- v1 files stay as they are: `evidence/jsc-cernbox-v1.json`, old runs, and `study.py`.
- OpenML runs (`jsc-v3`): weights load, but scoring them on CERNBox rows is refused.

## Which program should train new NeuraLUT baselines?

Either gives the same weights. Use `lutens train` for new runs, so that all architectures share one
record format. Finish a matrix that you started with `study.py` there if you like.
