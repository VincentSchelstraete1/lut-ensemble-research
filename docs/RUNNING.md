# Running the baselines

All commands run from the repository root with the environment active. `lutens COMMAND --help` lists
the options.

**Budget: 100 epochs**, decided on NeuraLUT-XS4 ([baseline/BUDGET.md](baseline/BUDGET.md)). It has not
been checked for LogicNets or PolyLUT, so step 1 comes first for those.

## Run times

Apple M4 Pro, CPU, 4 threads, one run at a time. Extrapolated from a few seconds of real training
steps on random data (`lutens time`).

| Hours per 100 epochs | N=1 | 4 | 8 | 16 | All four, 3 seeds |
|---|---:|---:|---:|---:|---:|
| NeuraLUT-XS | 0.14 | 0.55 | 1.1 | 2.1 | 11 |
| LogicNet-S | 0.06 | 0.20 | 0.38 | 0.74 | 4 |
| PolyLUT-XXS | 0.35 | 1.3 | 2.7 | 5.2 | 29 |
| PolyLUT-XS (archived) | not timed | 6.6 | 13.6 | not timed | needs a GPU |

Check: the finished 300-epoch NeuraLUT-XS4 run took 17.6 s per epoch, and this method predicts 19.7.
Expect errors of 10 to 20%. Each run's `run.json` records its real time. Up to three runs at once
should fit on 14 cores and do not change results, but each will be somewhat slower.

## 1. Is 100 epochs enough for this architecture?

Fix the rule before looking. BUDGET.md used: the shortest budget within 0.25 points of the best.

```bash
caffeinate -i lutens train --config configs/logicnets/s.yml --members 4 --seed 1101 --epochs 300 --snapshot-every 100 --out runs/convergence/logicnets-s-n4
```

```bash
lutens check runs/convergence/logicnets-s-n4/best-e0100.pt runs/convergence/logicnets-s-n4/best-e0200.pt runs/convergence/logicnets-s-n4/best.pt
```

About 0.6 hours for LogicNet-S and 4 hours for PolyLUT-XXS (`configs/polylut/xxs.yml`). The learning
rate restarts every 100 epochs, so the 100-epoch snapshot is what a 100-epoch run would have chosen.
The published recipe uses 1,000 epochs.

## 2. Baseline matrix

Commit first: `run.json` records whether the tree was clean. A plan lists the runs
([plans](../plans/README.md)). See what is done and what is missing:

```bash
lutens queue plans/baseline.yml --status
```

```bash
caffeinate -i lutens queue plans/baseline.yml --device cpu --jobs 2
```

- **To stop:** Ctrl-C. **To continue:** the same command. A run continues after its last finished epoch, with
  the same result as without the stop. This also works after a crash or a power cut.
- Each run has its own `.log` beside its folder. A failed run is tried once more (`--retries`) and does not
  stop the others.
- Finished runs are never repeated or overwritten. A folder with other settings is reported and left alone.
- Do not edit training code meanwhile. The queue notices, finishes what is running and starts nothing new.

One run alone: `lutens train`, and `lutens resume RUN` to continue it. Runs of `study.py`, and runs started
before this feature, cannot be resumed.

`N=1` keeps the shared input and output layers. The plain network without them is
`--members 1 --layout single`.

## 3. Look at the members, then prune

`lutens analyze RUN --out runs/analysis/NAME` shows how members differ, on `select` rows. See
[ANALYSIS.md](ANALYSIS.md).

`select` freezes its choices. `explore` measures them once, on other rows. Finish every `select` you
plan to compare before the first `explore`.

```bash
lutens select --run runs/baseline/neuralut-xs-n16-s1101 --keep 4 8 --selectors accuracy greedy random --out runs/experiments/neuralut-xs-n16-s1101
```

```bash
lutens explore runs/experiments/neuralut-xs-n16-s1101
```

```bash
lutens report runs/experiments/* --csv runs/experiments.csv
```

- **Main control.** Compare a pruned ensemble with a directly trained small one, at equal cost. The
  directly trained one is the `unpruned` row of its own `select`, for example of the N=4 run.
- `random` averages 32 random subsets.
- `lutens report ... --seeds` pairs strategies with their controls over training seeds.
- `exhaustive` tries every subset. It is refused when there are too many.
- Every accuracy here is a development result. `reserve` and `final_test` cannot be read.

### Fine-tuning

`finetune` trains the members of a frozen choice further. The result is a new run; the source is only read.

```bash
lutens finetune runs/experiments/neuralut-xs-n16-s1101 --selector greedy --keep 4 --epochs 20 --learning-rate 0.0003 --out runs/finetune/greedy4-s1101
```

- It prints accuracy on `checkpoint` rows before and after. Choose the epochs and the learning rate from
  these, never from `explore` rows.
- **Main control.** Give the directly trained small ensemble the same extra epochs: the same command on its
  own experiment, with `--selector unpruned`. Without it, a gain may come only from training longer.
- `--selector random:seed=0` shows whether the choice of members still matters after fine-tuning.
- The learning rate falls from the given value to zero in one cosine. Everything else is as in the source run.
- The best epoch is kept, counted from epoch 1. If every epoch is worse than the start, the result is too.
- To score it: `lutens select --run RUN --keep 4 --selectors accuracy --out ...`, then `lutens explore`. Finish
  all fine-tuning runs you plan to compare first. `lutens resume RUN` continues a stopped one.

## 4. Pools of separate runs

Several runs form one pool, of one architecture or several:

```bash
lutens select --run runs/baseline/neuralut-xs-n1-s1101 runs/baseline/logicnets-s-n1-s1101 runs/baseline/polylut-xxs-n1-s1101 --keep 2 --out runs/experiments/mixed-n1
```

Circuit cost is shown as unknown (`NaN`) for such pools, because separately trained checkpoints do not
share input or output quantizers and no circuit for that exists yet.

## 5. Cost estimate

```bash
lutens cost runs/baseline/neuralut-xs-n16-s1101 --keep-members 0 3 5 7
```
