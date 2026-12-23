# Results

## TLDR

Thus far pruning large ensembles has not proven far more accurate than directly training small ones and in most cases it is
less accurate.

Main results:

- Pruning alone loses accuracy when compared to directly training a small model
  ([results](#3-pruning-without-retraining)).
- Currently forward selection based pruning has proven most effective, closely followed by contribution based pruning (called
  greedy below).
- Retraining has been an effective method to close the gap but it has not shown very large advantages over directly trained
  models.
- After retraining, the choice of models matters little. Randomly chosen members with retraining were not much less accurate
  than contribution based pruning with retraining, despite the large difference without retraining.

All numbers so far, last updated 2026-12-23. They cover NeuraLUT-XS. The full LogicNets and PolyLUT runs are still
training. The [README](../README.md) has the short version and the steps to reproduce it.

**Main findings**

- Bigger ensembles are more accurate, but each step up helps less: 65.9%, 70.7%, 71.9% and 72.5% for 1, 4, 8 and 16
  members.
- Pruning without retraining is clearly worse than training a small ensemble directly. The best practical method, greedy,
  is 1.6 points behind at 8 members and 4.5 points behind at 4.
- Searching all 1,820 ways to keep 4 of 16 members only gains 0.6 points over greedy. A better choice of members is not
  enough by itself.
- 20 epochs of retraining close the gap on all three seeds. The pruned ensembles end at 70.9%, against 70.7% for the ones
  trained directly. That is a tie, not a win.
- Even randomly chosen members recover to 70.3% after retraining. Greedy's lead over random shrinks from 11.2 points to 0.6,
  so the choice of members matters much less once the ensemble is retrained.

## 1. Ensemble size

NeuraLUT-XS, 100 epochs. Validation accuracy in %, best epoch of each run.

| Members | Mac 1101 | 1102 | 1103 | Mac mean ± SD | GPU 1101 | 1102 | 1103 | GPU mean ± SD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 67.45 | 64.66 | 65.65 | 65.92 ± 1.41 | 67.69 | 65.13 | 66.29 | 66.37 ± 1.28 |
| 4 | 70.91 | 70.32 | 70.80 | 70.68 ± 0.31 | 70.43 | 70.47 | 70.58 | 70.49 ± 0.08 |
| 8 | 71.80 | 71.76 | 72.01 | 71.86 ± 0.13 | 72.09 | 71.66 | 72.15 | 71.96 ± 0.27 |
| 16 | 72.33 | 72.47 | 72.57 | 72.45 ± 0.12 | 72.65 | 72.59 | 72.54 | 72.59 ± 0.06 |

![Validation accuracy against 1, 4, 8 and 16 members, for the Mac and the GPU. The two lines almost coincide.](figures/size.svg)

**Figure 1.** Validation accuracy by ensemble size, mean ± standard deviation over three seeds. Points are shifted sideways
slightly for readability.

The same 12 runs were done on an Apple M4 Pro (CPU) and an RTX 3090 (GPU). The averages differ by at most 0.5 points, with
the largest difference for a single member, where seeds also differ most. All pruning results below use the Mac runs.

## 2. Number of epochs

One run of 300 epochs per architecture, with 4 members and seed 1101, to determine the best number of epochs to train on.
The number used is the shortest of 100, 200 or 300 epochs that was within 0.25 points of the best. Validation accuracy
in %.

| Model (4 members) | Best in 100 | Best in 200 | Best in 300 | Best epoch | Missed by stopping at 100 | Epochs used |
|---|---:|---:|---:|---:|---:|---:|
| NeuraLUT-XS | 70.91 | 70.91 | 71.12 | 292 | 0.21 | 100 |
| LogicNet-S | 71.61 | 72.15 | 72.15 | 190 | 0.55 | 200 |
| PolyLUT-XXS | 71.07 | 71.07 | 71.07 | 91 | 0.00 | 100 |

![Validation accuracy over 300 epochs for NeuraLUT-XS, LogicNet-S and PolyLUT-XXS.](figures/convergence.svg)

**Figure 2.** Validation accuracy during 300 epochs. The learning rate restarts at the dotted lines.

This was only checked for 4 members and one seed. These single runs were not used to rank the three architectures.

## 3. Pruning without retraining

Explore accuracy in %. "Against direct" compares with an ensemble trained directly at the smaller size, seed by seed. The
LUT counts are estimates.

| Members | Method | 1101 | 1102 | 1103 | Mean ± SD | Against direct (95% CI) | Est. LUTs |
|---|---|---:|---:|---:|---:|---:|---:|
| 4, trained directly | – | 71.09 | 70.65 | 70.95 | 70.89 ± 0.23 | – | 377 |
| 8, trained directly | – | 71.75 | 72.07 | 72.29 | 72.04 ± 0.27 | – | 783 |
| 16, trained directly | – | 72.32 | 72.70 | 73.06 | 72.69 ± 0.37 | – | 1601 |
| 16 → 8 | Greedy | 70.25 | 70.37 | 70.78 | 70.47 ± 0.28 | −1.57 ± 0.27 | 780 |
| 16 → 8 | Accuracy | 70.58 | 68.34 | 70.94 | 69.95 ± 1.41 | −2.08 ± 3.54 | 785 |
| 16 → 8 | Random (mean of 32) | 66.40 | 64.76 | 66.58 | 65.91 ± 1.00 | −6.12 ± 2.60 | 786 |
| 16 → 4 | Exhaustive | 67.94 | 67.45 | 65.49 | 66.96 ± 1.30 | −3.94 ± 3.29 | 379 |
| 16 → 4 | Greedy | 67.77 | 65.82 | 65.49 | 66.36 ± 1.24 | −4.54 ± 2.74 | 379 |
| 16 → 4 | Accuracy | 62.15 | 63.61 | 60.35 | 62.04 ± 1.64 | −8.86 ± 4.44 | 381 |
| 16 → 4 | Random (mean of 32) | 55.35 | 56.21 | 57.54 | 56.37 ± 1.10 | −14.53 ± 2.90 | 381 |
| 8 → 4 | Greedy | 67.74 | 64.87 | 69.64 | 67.42 ± 2.40 | −3.48 ± 5.55 | 381 |
| 8 → 4 | Accuracy | 67.34 | 61.04 | 66.76 | 65.04 ± 3.48 | −5.85 ± 8.11 | 383 |
| 8 → 4 | Random (mean of 32) | 61.72 | 62.15 | 65.47 | 63.11 ± 2.05 | −7.78 ± 5.07 | 379 |

- **Greedy** keeps dropping the member whose removal hurts the ensemble least.
- **Accuracy** keeps the members that are best on their own.
- **Random** keeps random members. Each value is the average of 32 random choices.
- **Exhaustive** tries every possible choice and keeps the one with the lowest loss.

![Two panels. Accuracy at 16, 8 and 4 members: trained directly 72.7%, 72.0% and 70.9%; greedy 70.5% at 8 and 66.4% at 4; accuracy 70.0% and 62.0%; random 65.9% and 56.4%. Differences from training directly with 95% intervals: at 8 members greedy -1.6 ± 0.3, accuracy -2.1 ± 3.5, random -6.1 ± 2.6; at 4 members exhaustive -3.9 ± 3.3, greedy -4.5 ± 2.7, accuracy -8.9 ± 4.4, random -14.5 ± 2.9.](figures/pruning.svg)

**Figure 3.** Pruning NeuraLUT-XS ensembles of 16 members, without retraining. (a) Accuracy on data not used for
training or pruning, mean ± standard deviation over three seeds. Points are shifted sideways slightly for
readability. (b) Difference from an ensemble trained directly at the same size, paired by seed, with 95%
t-intervals. Random is averaged over 32 choices per seed. Exhaustive is the best of all 1,820 groups of 4, chosen on
separate data.

![Accuracy after pruning. Keeping 8 of 16: trained directly 72.0%, greedy 70.5%, accuracy 70.0%, random 65.9%. Keeping 4 of 16: trained directly 70.9%, exhaustive search 67.0%, greedy 66.4%, accuracy 62.0%, random 56.4%.](figures/pruning-seeds.svg)

**Figure 4.** The same accuracies seed by seed. Circles are the three seeds and thick bars their mean.
The dashed line is an ensemble trained directly at the same size, and the number in brackets is the distance to it in points.

The estimated LUTs depend almost only on how many members are kept: about 100 per member, whichever method picks them. So
at the same size, the methods differ in accuracy but not in cost.

### Two more methods, tried in the notebook

Forward and diversity were tried in the [pruning notebook](../notebooks/README.md). Members were chosen on one half of the
`select` data and measured on the other half, so these numbers can't be compared with the table above. They are for trying
things out, and neither method has been scored on the explore data yet. Accuracy in %, without retraining.

| Members | Method | 1101 | 1102 | 1103 | Mean | Against greedy (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| 16 → 8 | Forward | 71.49 | 70.97 | 71.73 | 71.40 | +0.47 ± 1.19 |
| 16 → 8 | Greedy | 70.58 | 71.01 | 71.20 | 70.93 | – |
| 16 → 8 | Accuracy | 71.06 | 69.13 | 71.65 | 70.61 | −0.32 ± 3.36 |
| 16 → 8 | Diversity | 66.32 | 66.32 | 65.60 | 66.08 | −4.85 ± 1.70 |
| 16 → 8 | Random (mean of 32) | 66.94 | 65.25 | 67.13 | 66.44 | −4.49 ± 2.78 |
| 8 | Trained directly | 72.09 | 72.40 | 72.14 | 72.21 | +1.28 ± 0.75 |
| 16 → 4 | Forward | 68.13 | 68.00 | 66.36 | 67.49 | +0.74 ± 3.27 |
| 16 → 4 | Greedy | 66.88 | 66.27 | 67.11 | 66.75 | – |
| 16 → 4 | Accuracy | 62.62 | 64.20 | 61.27 | 62.70 | −4.06 ± 4.70 |
| 16 → 4 | Diversity | 58.07 | 54.55 | 62.71 | 58.45 | −8.31 ± 9.16 |
| 16 → 4 | Random (mean of 32) | 55.89 | 56.61 | 58.09 | 56.87 | −9.89 ± 2.50 |
| 4 | Trained directly | 71.42 | 70.73 | 71.05 | 71.07 | +4.31 ± 0.81 |

- **Forward** starts with no members and keeps adding the one that lowers the loss most.
- **Diversity** starts with the most accurate member and keeps adding the one that votes most differently from those already
  chosen.

Forward is slightly ahead of greedy on average, but not on every seed: it is behind on 1103 when keeping 4, and level on 1102
when keeping 8. Both intervals include zero. Diversity is far behind greedy and close to random. It only looks at how
different the votes are, not at whether they are right. With members this weak, a different vote may often just be a wrong one.

## 4. Retraining after pruning

The 4 members that greedy kept from each 16-member ensemble were trained for 20 more epochs with a learning rate of 0.0003.
The ensembles trained directly with 4 members got the same extra training, and so did two random choices of 4 members per
seed. Validation accuracy in %.

| Ensemble | Seed | Before | After 1 epoch | Best of 20 | After 20 |
|---|---:|---:|---:|---:|---:|
| Pruned 16 → 4 (greedy) | 1101 | 67.21 | 69.83 | 71.15 (epoch 14) | 71.08 |
| Pruned 16 → 4 (greedy) | 1102 | 65.25 | 70.15 | 71.01 (epoch 8) | 70.90 |
| Pruned 16 → 4 (greedy) | 1103 | 65.05 | 69.80 | 70.68 (epoch 19) | 70.44 |
| **Pruned 16 → 4 (greedy)** | **mean** | **65.84** | **69.93** | **70.94** | **70.81** |
| Pruned 16 → 4 (random, choice 0) | 1101 | 47.75 | 66.14 | 69.49 (epoch 17) | 69.34 |
| Pruned 16 → 4 (random, choice 0) | 1102 | 55.81 | 68.41 | 69.74 (epoch 19) | 69.03 |
| Pruned 16 → 4 (random, choice 0) | 1103 | 65.64 | 69.74 | 71.02 (epoch 14) | 70.39 |
| Pruned 16 → 4 (random, choice 1) | 1101 | 48.70 | 67.73 | 70.64 (epoch 6) | 69.94 |
| Pruned 16 → 4 (random, choice 1) | 1102 | 52.13 | 67.74 | 69.94 (epoch 13) | 69.21 |
| Pruned 16 → 4 (random, choice 1) | 1103 | 58.06 | 70.05 | 71.11 (epoch 8) | 70.92 |
| **Pruned 16 → 4 (random)** | **mean** | **54.68** | **68.30** | **70.32** | **69.80** |
| Trained directly with 4 | 1101 | 70.91 | 70.68 | 70.68 (epoch 1) | 70.44 |
| Trained directly with 4 | 1102 | 70.32 | 70.08 | 70.23 (epoch 12) | 70.10 |
| Trained directly with 4 | 1103 | 70.80 | 70.13 | 70.61 (epoch 18) | 69.14 |
| **Trained directly with 4** | **mean** | **70.68** | **70.30** | **70.51** | **69.89** |

| Greedy minus direct (points) | 1101 | 1102 | 1103 | Mean (95% CI) |
|---|---:|---:|---:|---:|
| Before retraining, both | −3.69 | −5.07 | −5.75 | −4.84 ± 2.60 |
| Greedy after retraining, direct as it was | +0.24 | +0.68 | −0.12 | +0.27 ± 1.00 |
| Both after retraining, best epoch | +0.47 | +0.78 | +0.06 | +0.44 ± 0.89 |
| Both after retraining, last epoch | +0.64 | +0.81 | +1.30 | +0.91 ± 0.85 |

Random compared with greedy, after averaging the two random choices of each seed:

| Random minus greedy (points) | 1101 | 1102 | 1103 | Mean (95% CI) |
|---|---:|---:|---:|---:|
| Before retraining | −18.99 | −11.28 | −3.20 | −11.16 ± 19.61 |
| After retraining, best epoch | −1.08 | −1.16 | +0.39 | −0.62 ± 2.17 |
| After retraining, last epoch | −1.44 | −1.78 | +0.22 | −1.00 ± 2.66 |

![(a) Average validation accuracy before and after 20 extra epochs: pruned 65.8% to 70.9%, trained directly 70.7% to 70.5%. (b) Distance of the pruned ensembles to the directly trained ones: -4.8 points before retraining, +0.3 after.](figures/recovery.svg)

**Figure 5.** Retraining 4-member ensembles for 20 epochs, on validation data. The pruned ones are the greedy choices. (a)
Accuracy before and after. Thick lines are the mean, thin lines the three seeds. (b) How far the pruned ensembles are from
the directly trained ones before their extra training. Bars are the mean, circles the seeds. "After" is the best of the 20
epochs.

![Validation accuracy during 20 extra epochs. The pruned ensembles start near 66% and reach the directly trained ones within a few epochs.](figures/retraining.svg)

**Figure 6.** Validation accuracy after each of the 20 extra epochs. Thick lines are the mean over three seeds, thin lines the
single seeds.

- Most of the recovery happens in the first epoch, from 65.8% to 69.9% on average for greedy.
- The extra training did not improve the directly trained ensembles on any seed.
- Greedy with retraining is ahead on two seeds and slightly behind on one, compared with the direct ensembles as they were.
  The interval includes zero, so this does not show that pruning is better.
- After the last epoch it is ahead on all three seeds, but part of that comes from one direct run (seed 1103) dropping to
  69.1% in its final epoch.
- Random choices recover almost as well as greedy. They start 11.2 points lower and end 0.6 points lower, behind on two seeds
  and ahead on one. With only three seeds, this can't show whether greedy keeps a small advantage.
- Getting there costs more training: a 16-member ensemble takes about 113 minutes on the Mac, a 4-member one about 30.
- These are validation numbers. The retrained ensembles have not been scored on the explore data yet.

## 5. What the members look like

Measured on the data used for choosing members, in %.

| Ensemble | Ensemble accuracy | Average member alone | Best member alone | Average agreement of two members | Lost by dropping one member (points) |
|---|---:|---:|---:|---:|---:|
| 4 members, seed 1101 | 70.82 | 47.24 | 55.61 | 41.46 | 1.1 to 3.7 |
| 4 members, seed 1102 | 70.10 | 52.81 | 58.07 | 46.01 | 2.1 to 3.2 |
| 4 members, seed 1103 | 70.65 | 45.93 | 52.35 | 34.29 | 1.9 to 10.3 |
| 16 members, seed 1101 | 72.12 | 37.08 | 49.73 | 37.70 | 0.1 to 0.6 |

Members are weak alone and only work well as a group. In the 16-member ensemble the average member is right 37% of the
time, and any one of them can be dropped at little cost. In the 4-member ensembles each member matters much more. This may
explain why keeping the most accurate members works poorly: being good alone is not the same as being useful to the group.
Only one 16-member ensemble has been analysed this way.

## 6. Training time

Measured one run at a time, on an RTX 3090 and on the CPU of the same machine.

| Hours per 100 epochs | 4 members, GPU | 4 members, CPU | 16 members, GPU | 16 members, CPU |
|---|---:|---:|---:|---:|
| NeuraLUT-XS | 0.61 | 1.24 | 1.74 | 4.63 |
| LogicNet-S | 0.61 | 0.47 | 1.77 | 1.77 |
| PolyLUT-XXS | 0.52 | 2.66 | 1.28 | 10.57 |

The GPU helps most for PolyLUT and not at all for LogicNet-S. Running 3 trainings at once on one GPU gives about 2.7 times
the total speed. Going from 3 to 12 at once adds little (2.9 times).

## Not known yet

- Whether any of this holds for LogicNets and PolyLUT. Their 24 runs are in progress, with 200 epochs for LogicNet-S and
  100 for PolyLUT-XXS.
- Explore accuracy of the retrained ensembles.
- Retraining after 16 → 8, after other pruning methods, or for more than 20 epochs.
- Whether greedy keeps a small advantage over random after retraining. That needs more seeds.
- Explore accuracy of the forward and diversity methods.
- Real hardware cost. No circuit has been through Vivado, so LUT counts are estimates and clock speed is unknown.
- Accuracy on the final test data, which is kept for the end.
