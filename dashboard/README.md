# Dashboard

A local, read-only view of the experiments. It reads the files that `lutens` and `study.py` already write. There is no second database, and nothing leaves this computer.

## Start

Build the pages once, and again after changing them. This needs Node.js 20.19 or newer. From the repository root:

```bash
npm --prefix dashboard/web ci
```

```bash
npm --prefix dashboard/web run build
```

Then, from any folder:

```bash
lutens dashboard
```

It opens <http://localhost:8321> in your browser. Ctrl+C stops it. It is safe to start and stop during training. If the pages are not built, it prints the two commands above.

| Option | Meaning |
| --- | --- |
| `--runs FOLDER [FOLDER ...]` | runs folders to show together, for this start only |
| `--port 8400` | use another port |
| `--no-open` | do not open the browser |

To always show the same folders, for example the original NeuraLUT study beside this project, list them in `dashboard/folders.txt`. Git ignores this file. Relative paths start at the repository root:

```text
/path/to/logic-nets/runs
runs
```

Without `--runs`, the command uses `$LUTENS_DASHBOARD_RUNS` (folders separated by `:`), then `folders.txt`, then `runs/`.

`python3 -m dashboard`, from the repository root, does the same without the training packages.

To work on the pages with instant reload, keep `lutens dashboard` running, run `npm --prefix dashboard/web run dev` and open <http://localhost:5173>.

## What it promises

- **Read-only.** The server only answers GET requests, only from this computer, and opens files only for reading. It reads a fixed list of file names (`READABLE` in `server/files.py`), which does not include datasets, row lists or score files. Checkpoints are never loaded. Only their size is read.
- **Protected rows stay protected.** Pruning experiments that used `reserve` or `final_test` are listed as withheld, without numbers. Member analyses are shown only if they were made on `select` rows.
- **Unknown is a dash.** Missing values are `null` in the API and `–` on the pages, never zero.
- **Only comparable runs share a chart.** A comparable group has the same dataset file, training and validation rows, epochs, batch size, learning rate, cycle length and aggregation. The curve overlay on Experiments is the exception, and it says when groups are mixed.
- **Smoke tests are hidden** until you turn them on, and are then marked everywhere, also in exported figures.
- **Logs that are being written are safe.** A half-written last line is skipped, and the last good copy of a record stays until the new one is complete.

## Reading the numbers

- Validation accuracy comes from the `checkpoint` rows, which also choose the best epoch. It is slightly optimistic. Tied classes share credit; the argmax value is in the table view of each run.
- Pruning accuracy comes from the `explore` rows, after the choice was frozen. Do not compare it with validation accuracy.
- "Trained directly" ensembles appear beside pruned ones only if they have their own `select` and `explore` on the same split.
- Training accuracy is not saved by the trainers, so the pages say so.
- Ensemble explorer needs `lutens analyze`. Its numbers, and the seed comparisons on Model comparison and Pruning, are explained in [docs/ANALYSIS.md](../docs/ANALYSIS.md).
- Planner reads `plans/*.yml`. It writes text and commands for you to copy, and never runs or saves anything. It needs the project environment, so start it with `lutens dashboard`.
- A run counts as "Stopped?" when its record says running but its log has not grown for a while.

## Show hardware results

Three sources appear on the Hardware page by themselves, if they are in a runs folder:

| Source | Shows |
| --- | --- |
| `lutens export RUN --out runs/rtl/NAME` | estimated LUTs, registers and clocks, with the parts of the circuit |
| `lutens import JOB` | Vivado results, in `runs/hardware`. See [HARDWARE.md](../docs/HARDWARE.md) |
| `lutens select` and `lutens explore` | estimated LUTs of every pruned ensemble |

A record says which weights and members it is about, and gets the accuracy of exactly that circuit: validation rows for a complete run, explore rows for a pruned one. If that was never measured, the accuracy stays unknown.

- **Budgets** apply together. A circuit with an unknown value never meets a budget.
- **Frontiers** can be drawn per stage, for one architecture against mixed ensembles, or per architecture. Estimates and measurements never share one.
- **Parts** are shown apart from complete circuits. Only estimates are stacked, because measured parts need not add up.

The output of `lutens cost`, saved as `runs/hardware/CHECKPOINT_HASH.json`, and a file called `hardware*.json` inside a run folder work too. The record's own stage (`estimated`, `synthesized` or `placed_and_routed`) decides its marker, and each stage has its own Pareto line.

## Extend it

| To add | Change |
| --- | --- |
| An architecture | `ARCHITECTURES` in `web/src/lib/registry.ts` (name, colours, marker). Unlisted ones already appear in blue. |
| A pruning method | Nothing to see its results. For a nice name, colour and note, add it to `SELECTORS`. |
| A pair measure | Return it in `src/lutens/analyze.py` and add it to `PAIR_MEASURES`. |
| A combiner | Nothing to see its results. Update `COMBINERS` for its card. |
| A metric per run | Return it in `server/runs.py`, add it to `Run` in `lib/types.ts` and to `RUN_METRICS`. |
| A hardware measure | The same with `server/extras.py` and `HARDWARE_METRICS`. |
| A saved file | Add its name to `READABLE` in `server/files.py`. Never add files with protected rows. |
| A figure | Build it in `components/figures.tsx` with `Figure`. Table view and SVG, PNG and CSV export come with it. |
| A milestone | `milestones` in `server/extras.py`. |

Statistics over seeds are in `src/lutens/stats.py`, which the command line uses too. `lib/analysis.ts` holds the other calculations (groups, means, Pareto) without any page code, and `lib/charts.ts` holds the look of all charts. If you change chart colours, check that colour-blind readers can still tell them apart.

## Test

```bash
python3 -m unittest dashboard.tests.test_server
```

```bash
npm --prefix dashboard/web test
```

`reference/` holds one real Vivado result archived by the LogicNets authors, read with `lutens.hardware.vivado`.
