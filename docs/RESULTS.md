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

All numbers so far, last updated 2026-12-23. Sections 1 to 6 are mostly about NeuraLUT-XS.
[Section 8](#8-pruning-all-three-architectures) has the pruning results for LogicNets and PolyLUT too. The
[README](../README.md) has the short version and the steps to reproduce it.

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
- Pruning without retraining gives the same picture for LogicNets and PolyLUT: forward and greedy work best, but stay 1.2 to
  1.9 points behind training directly at 8 members and 3.4 to 6.1 behind at 4.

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

The same 12 runs were done on an Apple M4 Pro (CPU) and an RTX 3090 (GPU). The averages differ by at most 0.5 points,
with the largest difference for a single member, where seeds also differ most. Sections 3 to 5 use the Mac runs, section
8 the GPU runs.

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
things out. Section 8 has a proper test of both methods, on the GPU-trained ensembles. Accuracy in %, without retraining.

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

## 7. Recreating AmigoLUT's results

The ensembles trained here, before any pruning, next to the ones in the
[AmigoLUT paper](https://kastner.ucsd.edu/wp-content/uploads/2025/01/admin/fpga25-amigoLUT.pdf). Accuracy in %, trained on the
GPU, mean ± standard deviation over three seeds. NeuraLUT-XS and PolyLUT-XXS had 100 epochs, LogicNet-S 200.

| Model | Members | Paper | 1101 | 1102 | 1103 | Here, mean ± SD | Difference (points) |
|---|---:|---:|---:|---:|---:|---:|---:|
| NeuraLUT-XS | 1 | 65.6 | 67.47 | 64.90 | 66.28 | 66.22 ± 1.29 | +0.6 |
| NeuraLUT-XS | 4 | 71.1 | 70.34 | 70.30 | 70.49 | 70.38 ± 0.10 | −0.7 |
| NeuraLUT-XS | 8 | 72.0 | 71.98 | 71.63 | 72.14 | 71.92 ± 0.26 | −0.1 |
| NeuraLUT-XS | 16 | 72.9 | 72.64 | 72.67 | 72.49 | 72.60 ± 0.10 | −0.3 |
| LogicNet-S | 1 | 69.8 | 68.52 | 69.46 | 68.55 | 68.84 ± 0.54 | −1.0 |
| LogicNet-S | 4 | 72.0 | 72.17 | 71.78 | 71.89 | 71.95 ± 0.20 | −0.1 |
| LogicNet-S | 8 | 72.5 | 72.56 | 72.75 | 72.49 | 72.60 ± 0.13 | +0.1 |
| LogicNet-S | 16 | 72.9 | 73.03 | 72.88 | 72.89 | 72.93 ± 0.08 | 0.0 |
| PolyLUT-XXS | 1 | 68.0 | 67.46 | 65.96 | 66.29 | 66.57 ± 0.79 | −1.4 |
| PolyLUT-XXS | 4 | 71.5 | 71.12 | 71.15 | 71.15 | 71.14 ± 0.02 | −0.4 |
| PolyLUT-XXS | 8 | 72.1 | 71.96 | 71.88 | 71.98 | 71.94 ± 0.05 | −0.2 |
| PolyLUT-XXS | 16 | 72.7 | 72.30 | 72.46 | 72.73 | 72.50 ± 0.21 | −0.2 |

The paper gives no ± for its numbers and doesn't say how many seeds it used. NeuraLUT-XS with 4 and 16 members comes from its
Table 4. The other paper values were read from Figure 9.

- All nine ensembles are within 0.7 points of the paper, and eight of them within 0.4.
- Accuracy levels off in the same way: most of the gain comes from the first 4 members, and little from going from 8 to 16.
- Single networks differ more, by up to 1.4 points. The ones here have the same shared input and output layers as the
  ensembles. The authors' saved settings for NeuraLUT and PolyLUT don't, so that row is not a like-for-like comparison.

This is close to the paper, but not an exact reproduction:

- **Other data.** The paper reports test accuracy. The numbers here are validation accuracy, and the same data picked the best
  epoch, so they may be slightly high.
- **Less training.** The authors' saved settings use 1,000 epochs. The runs here also train on about 20% fewer jets, because
  some are kept apart for pruning and testing.
- **Ties.** Here a tie between classes goes to the first class, as in the authors' code. Section 1 splits ties evenly, so its
  NeuraLUT averages differ by up to 0.2 points.
- **Hardware.** The LUT counts and speeds in the paper have not been checked, because no circuit has been through Vivado.

## 8. Pruning all three architectures

The same experiment as in section 3, now with the GPU-trained ensembles of section 7 and all three architectures. It adds the
forward and diversity methods. Members were chosen on the `select` data, and the choices were fixed before any of them was
scored on the explore data. Nothing was retrained. Explore accuracy in %, mean ± standard deviation over three seeds.

| Members | Method | NeuraLUT-XS | LogicNet-S | PolyLUT-XXS |
|---|---|---:|---:|---:|
| 8 | Trained directly | 72.09 ± 0.17 | 72.72 ± 0.04 | 72.08 ± 0.17 |
| 16 → 8 | Forward | 70.78 ± 0.18 | 71.45 ± 0.48 | 70.16 ± 0.63 |
| 16 → 8 | Greedy | 70.90 ± 0.29 | 71.15 ± 0.22 | 70.15 ± 0.76 |
| 16 → 8 | Accuracy | 65.84 ± 5.35 | 68.74 ± 1.56 | 67.67 ± 0.68 |
| 16 → 8 | Diversity | 65.67 ± 4.46 | 69.55 ± 1.85 | 64.43 ± 6.09 |
| 16 → 8 | Random (mean of 32) | 65.93 ± 1.09 | 68.28 ± 0.11 | 66.14 ± 1.12 |
| 4 | Trained directly | 70.69 ± 0.28 | 72.20 ± 0.06 | 71.31 ± 0.03 |
| 16 → 4 | Exhaustive | 67.26 ± 1.85 | 67.62 ± 1.64 | 65.19 ± 1.66 |
| 16 → 4 | Forward | 67.26 ± 1.85 | 67.62 ± 1.64 | 65.19 ± 1.66 |
| 16 → 4 | Greedy | 67.14 ± 2.04 | 66.47 ± 0.66 | 65.20 ± 1.77 |
| 16 → 4 | Accuracy | 63.88 ± 1.12 | 63.17 ± 4.46 | 62.56 ± 2.24 |
| 16 → 4 | Diversity | 56.57 ± 3.46 | 65.81 ± 3.28 | 61.96 ± 0.69 |
| 16 → 4 | Random (mean of 32) | 55.63 ± 1.59 | 60.64 ± 0.28 | 57.07 ± 0.36 |

![Accuracy against ensemble size for NeuraLUT-XS, LogicNet-S and PolyLUT-XXS. In all three, training directly is best, forward and greedy are close together below it, and accuracy and random are lower.](figures/architectures.svg)

**Figure 7.** Pruning 16-member ensembles of each architecture, without retraining. Mean ± standard deviation over three seeds.
Points are shifted sideways slightly for readability. Diversity is left out here and shown in Figure 8.

![Accuracy of every method and seed. Keeping 4 of 16, forward and exhaustive search are 3.4, 4.6 and 6.1 points below training directly for NeuraLUT-XS, LogicNet-S and PolyLUT-XXS.](figures/architectures-seeds.svg)

**Figure 8.** The same accuracies seed by seed, with all methods. Circles are the three seeds and thick bars their mean. The
dashed line is an ensemble trained directly at the same size. The numbers are its accuracy and, for the other rows, the
distance to it in points.

- The pattern is the same for all three. Without retraining, every method is below training directly on every seed.
- Forward and greedy are the best methods everywhere. They are 1.2 to 1.9 points behind training directly when keeping 8, and
  3.4 to 6.1 points behind when keeping 4.
- Forward and greedy can't be told apart. The largest difference is 1.15 points for LogicNet-S with 4 members, and it comes
  from one seed.
- When keeping 4, forward picked exactly the same members as the exhaustive search in all nine cases. Greedy did so in four. So
  forward finds the group with the lowest loss without trying all 1,820, but that group is still well below training directly.
- When keeping 8, forward's choice was always among the nine best of all 12,870 groups by loss. The very best group was only
  0.15 points more accurate on average, measured on the data used for choosing.
- Keeping the most accurate or the most different members is unreliable. The result depends a lot on the seed, and in some
  cases it is worse than the average random choice.
- A LogicNet-S member costs about 300 estimated LUTs, against about 100 for the other two. Within one architecture the methods
  cost nearly the same.

The architectures differ in size and training length, so this does not show which one is best.

<details>
<summary>Every seed, with the difference from training directly and the estimated LUTs</summary>

| Model | Members | Method | 1101 | 1102 | 1103 | Mean ± SD | Against direct (95% CI) | Est. LUTs |
|---|---|---|---:|---:|---:|---:|---:|---:|
| NeuraLUT-XS | 16 | Trained directly | 72.76 | 72.77 | 72.75 | 72.76 ± 0.01 | – | 1601 |
| NeuraLUT-XS | 8 | Trained directly | 72.22 | 71.91 | 72.15 | 72.09 ± 0.17 | – | 783 |
| NeuraLUT-XS | 16 → 8 | Forward | 70.59 | 70.80 | 70.94 | 70.78 ± 0.18 | −1.32 ± 0.69 | 781 |
| NeuraLUT-XS | 16 → 8 | Greedy | 70.59 | 71.17 | 70.94 | 70.90 ± 0.29 | −1.20 ± 1.11 | 783 |
| NeuraLUT-XS | 16 → 8 | Accuracy | 59.84 | 67.55 | 70.12 | 65.84 ± 5.35 | −6.26 ± 13.49 | 786 |
| NeuraLUT-XS | 16 → 8 | Diversity | 60.84 | 66.55 | 69.62 | 65.67 ± 4.46 | −6.42 ± 11.24 | 786 |
| NeuraLUT-XS | 16 → 8 | Random (mean of 32) | 66.61 | 64.67 | 66.51 | 65.93 ± 1.09 | −6.17 ± 2.31 | 786 |
| NeuraLUT-XS | 4 | Trained directly | 70.39 | 70.96 | 70.70 | 70.69 ± 0.28 | – | 377 |
| NeuraLUT-XS | 16 → 4 | Exhaustive | 68.74 | 65.18 | 67.85 | 67.26 ± 1.85 | −3.43 ± 5.27 | 377 |
| NeuraLUT-XS | 16 → 4 | Forward | 68.74 | 65.18 | 67.85 | 67.26 ± 1.85 | −3.43 ± 5.27 | 377 |
| NeuraLUT-XS | 16 → 4 | Greedy | 68.74 | 64.84 | 67.85 | 67.14 ± 2.04 | −3.54 ± 5.73 | 377 |
| NeuraLUT-XS | 16 → 4 | Accuracy | 63.28 | 65.18 | 63.19 | 63.88 ± 1.12 | −6.80 ± 2.25 | 379 |
| NeuraLUT-XS | 16 → 4 | Diversity | 53.54 | 55.85 | 60.33 | 56.57 ± 3.46 | −14.11 ± 8.34 | 381 |
| NeuraLUT-XS | 16 → 4 | Random (mean of 32) | 55.98 | 53.89 | 57.02 | 55.63 ± 1.59 | −15.06 ± 4.43 | 381 |
| LogicNet-S | 16 | Trained directly | 73.28 | 73.26 | 73.31 | 73.28 ± 0.03 | – | 4823 |
| LogicNet-S | 8 | Trained directly | 72.72 | 72.76 | 72.68 | 72.72 ± 0.04 | – | 2406 |
| LogicNet-S | 16 → 8 | Forward | 71.24 | 71.12 | 72.00 | 71.45 ± 0.48 | −1.27 ± 1.28 | 2401 |
| LogicNet-S | 16 → 8 | Greedy | 71.24 | 70.90 | 71.32 | 71.15 ± 0.22 | −1.57 ± 0.64 | 2387 |
| LogicNet-S | 16 → 8 | Accuracy | 69.71 | 66.94 | 69.57 | 68.74 ± 1.56 | −3.98 ± 3.95 | 2402 |
| LogicNet-S | 16 → 8 | Diversity | 67.75 | 71.44 | 69.46 | 69.55 ± 1.85 | −3.17 ± 4.54 | 2391 |
| LogicNet-S | 16 → 8 | Random (mean of 32) | 68.16 | 68.38 | 68.31 | 68.28 ± 0.11 | −4.44 ± 0.27 | 2397 |
| LogicNet-S | 4 | Trained directly | 72.26 | 72.15 | 72.20 | 72.20 ± 0.06 | – | 1198 |
| LogicNet-S | 16 → 4 | Exhaustive | 67.19 | 66.23 | 69.43 | 67.62 ± 1.64 | −4.59 ± 4.03 | 1191 |
| LogicNet-S | 16 → 4 | Forward | 67.19 | 66.23 | 69.43 | 67.62 ± 1.64 | −4.59 ± 4.03 | 1191 |
| LogicNet-S | 16 → 4 | Greedy | 67.19 | 66.34 | 65.89 | 66.47 ± 0.66 | −5.73 ± 1.56 | 1183 |
| LogicNet-S | 16 → 4 | Accuracy | 58.02 | 65.69 | 65.80 | 63.17 ± 4.46 | −9.03 ± 11.20 | 1187 |
| LogicNet-S | 16 → 4 | Diversity | 62.03 | 67.56 | 67.84 | 65.81 ± 3.28 | −6.39 ± 8.27 | 1170 |
| LogicNet-S | 16 → 4 | Random (mean of 32) | 60.95 | 60.59 | 60.39 | 60.64 ± 0.28 | −11.56 ± 0.62 | 1185 |
| PolyLUT-XXS | 16 | Trained directly | 72.53 | 72.59 | 73.03 | 72.72 ± 0.28 | – | 1599 |
| PolyLUT-XXS | 8 | Trained directly | 72.26 | 71.92 | 72.07 | 72.08 ± 0.17 | – | 781 |
| PolyLUT-XXS | 16 → 8 | Forward | 69.44 | 70.58 | 70.46 | 70.16 ± 0.63 | −1.92 ± 1.96 | 787 |
| PolyLUT-XXS | 16 → 8 | Greedy | 69.29 | 70.72 | 70.45 | 70.15 ± 0.76 | −1.93 ± 2.30 | 783 |
| PolyLUT-XXS | 16 → 8 | Accuracy | 67.51 | 67.08 | 68.41 | 67.67 ± 0.68 | −4.41 ± 1.63 | 781 |
| PolyLUT-XXS | 16 → 8 | Diversity | 67.59 | 68.29 | 57.42 | 64.43 ± 6.09 | −7.65 ± 15.12 | 783 |
| PolyLUT-XXS | 16 → 8 | Random (mean of 32) | 65.11 | 65.97 | 67.33 | 66.14 ± 1.12 | −5.94 ± 2.99 | 784 |
| PolyLUT-XXS | 4 | Trained directly | 71.33 | 71.27 | 71.33 | 71.31 ± 0.03 | – | 380 |
| PolyLUT-XXS | 16 → 4 | Exhaustive | 65.34 | 63.46 | 66.77 | 65.19 ± 1.66 | −6.12 ± 4.05 | 382 |
| PolyLUT-XXS | 16 → 4 | Forward | 65.34 | 63.46 | 66.77 | 65.19 ± 1.66 | −6.12 ± 4.05 | 382 |
| PolyLUT-XXS | 16 → 4 | Greedy | 65.14 | 63.46 | 66.99 | 65.20 ± 1.77 | −6.11 ± 4.32 | 381 |
| PolyLUT-XXS | 16 → 4 | Accuracy | 60.83 | 61.76 | 65.09 | 62.56 ± 2.24 | −8.75 ± 5.54 | 377 |
| PolyLUT-XXS | 16 → 4 | Diversity | 61.16 | 62.45 | 62.25 | 61.96 ± 0.69 | −9.35 ± 1.77 | 377 |
| PolyLUT-XXS | 16 → 4 | Random (mean of 32) | 56.79 | 56.93 | 57.48 | 57.07 ± 0.36 | −14.24 ± 0.88 | 379 |

</details>

## Next steps

In this order. Each step is compared with an ensemble trained directly at the same size, which gets the same extra help, over
three seeds.

1. **Forward + retraining.** Retrain what forward kept, at 8 and 4 members, for all three architectures. This shows whether
   retraining closes the gap for LogicNets and PolyLUT too, as it did for NeuraLUT.
2. **Forward + learned aggregation.** Give each member a weight instead of just adding the outputs, then a weight per member
   and class. After that, quantized stacking, so that the weights stay cheap in hardware.
3. **Knowledge distillation.** Train the pruned ensemble to copy the outputs of the original 16 members.
4. **Pruning-aware joint training.** Train the large ensemble so that it already expects to lose members.
5. **Hardware-aware heterogeneous pruning.** Mix members of different types and sizes, and choose them by accuracy and cost
   together. This needs real LUT counts and clock speeds from Vivado first.

**Lower priority: other ways of choosing members.** These are forward + local search, error correlation, double-fault, K-means
clustering, class-aware and learned weight-based pruning. Forward already finds the best or nearly the best group by loss
(section 8), so there is little left to gain before retraining. They could still help if they pick members that retrain better.

**Still to measure**

- Explore accuracy of the retrained ensembles.
- Whether greedy or forward keeps a small advantage over random after retraining. That needs more seeds.
- Retraining for more than 20 epochs.
- Real hardware cost. No circuit has been through Vivado, so LUT counts are estimates and clock speed is unknown.
- Accuracy on the final test data, which is kept for the end.
