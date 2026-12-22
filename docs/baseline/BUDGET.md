# Training budget decision · 2026-12-21

**Decision: 100 epochs** (one 100-epoch cosine cycle) for the primary baseline matrix.

## Rule (fixed before the run)

Choose the shortest budget in {100, 200, 300} whose best checkpoint-role
tie-split accuracy is within 0.25 percentage points of the best, assuming the
loss has stabilized.

## Evidence

Run `runs/cernbox-xs4-e300/xs4-1101`: XS4, seed 1101, CERNBox, sum, 3-bit members,
300 epochs, snapshots every 100 epochs. Commit `f8970781`, clean tree, 4 threads,
1.47 h wall time. Output of `convergence.py`:

| Stop | Best epoch | Best val acc % | Val loss at best | Val loss at cycle end | Train loss at end |
|---:|---:|---:|---:|---:|---:|
| 100 | 95 | 70.906 | 0.8247 | 0.8338 | 0.8443 |
| 200 | 168 | 70.915 | 0.8235 | 0.8244 | 0.8431 |
| 300 | 292 | 71.116 | 0.8199 | 0.8259 | 0.8362 |

Binomial standard error at 32,768 checkpoint rows: 0.25 pp.

## Reasoning

- The 100-epoch best is 0.21 pp below the 300-epoch best, inside the threshold.
- The 300-epoch figure is the best of three times as many validation checks, so part of that gain is likely selection optimism.
- **Caveat.** The loss had not fully stabilized: validation loss at the best checkpoint and training loss still fell slowly up to 300 epochs. So this budget probably leaves a little accuracy unrealized, likely a few tenths of a point.
- **Comparisons.** Size comparisons use the same budget for every size, so they remain like-for-like. Absolute accuracies should be reported as 100-epoch results.
- **One seed, validation role only.** The final test was not used.
- **Not tested.** Whether larger ensembles need more epochs than XS4 was not checked.
- **Cost.** About 10 h for the 12-run matrix, against about 30 h at 300 epochs.
