# LUT ensemble research

This repo aims to build on the research in the AmigoLUT paper,
[*Greater than the Sum of its LUTs*](https://doi.org/10.1145/3706628.3708874) by Weng et al. (FPGA '25). It
focuses on making ensembles of LUT-based neural networks smaller while keeping their accuracy, by pruning
members and improving how their outputs are combined.

The code started from the [AmigoLUT repo](https://github.com/oliviaweng/logicnets), which builds on LogicNets,
PolyLUT and NeuraLUT.

1. [Results so far](#1-results-so-far)
2. [Install](#2-install)
3. [Get the data](#3-get-the-data)
4. [Check that it works](#4-check-that-it-works)
5. [Reproduce results](#5-reproduce-results)
6. [Adding pruning methods](#6-adding-pruning-methods)
7. [Pruning notebook](#7-pruning-notebook)
8. [Dashboard](#8-dashboard)

## 1. Results so far

These are early results for NeuraLUT-XS on the jet data, trained for 100 epochs with three seeds. The final
test data hasn't been used yet.

Bigger ensembles are more accurate, but each step up helps less. Average validation accuracy is 65.9% with 1 member, 70.7%
with 4, 71.9% with 8 and 72.5% with 16.

The 16-member ensembles were then pruned in three simple ways. Greedy keeps dropping the member whose removal hurts the
group least. Accuracy keeps the members that do best on their own. Random keeps random members.

![Two panels. Accuracy at 16, 8 and 4 members: trained directly 72.7%, 72.0% and 70.9%; greedy 70.5% at 8 and 66.4% at 4; accuracy 70.0% and 62.0%; random 65.9% and 56.4%. Differences from training directly with 95% intervals: at 8 members greedy -1.6 ± 0.3, accuracy -2.1 ± 3.5, random -6.1 ± 2.6; at 4 members exhaustive -3.9 ± 3.3, greedy -4.5 ± 2.7, accuracy -8.9 ± 4.4, random -14.5 ± 2.9.](docs/figures/pruning.svg)

**Figure 1.** Pruning NeuraLUT-XS ensembles of 16 members, without retraining. (a) Accuracy on data not used for
training or pruning, mean ± standard deviation over three seeds. Points are shifted sideways slightly for
readability. (b) Difference from an ensemble trained directly at the same size, paired by seed, with 95%
t-intervals. Random is averaged over 32 choices per seed. Exhaustive is the best of all 1,820 groups of 4, chosen on
separate data.

Greedy works best of the three, but it still ends up 1.6 to 4.5 points below an ensemble trained directly at the same size,
for about the same estimated LUTs. Nothing was retrained here.

To see whether a smarter method could close that gap, an exhaustive search tried every possible way to keep 4 of the 16
members, 1,820 in total, and kept the group with the lowest loss. It averages 67.0%, only 0.6 points better than greedy, and
for one seed it picked exactly the same members. That is still 3.9 points below training 4 members directly, so choosing
better members doesn't seem to be enough on its own.

Retraining closes the gap. The 4 members greedy kept from each 16-member ensemble were trained for 20 more epochs. On
average, validation accuracy went from 65.8% to 70.9%, mostly in the first epoch. The ensembles trained directly with 4
members had 70.7%, and the same extra training didn't improve them. The pruned ensembles catch up but aren't clearly
better, since the difference is smaller than the spread between seeds. They also take longer to make, because 16 members
have to be trained first.

![(a) Average validation accuracy before and after 20 extra epochs: pruned 65.8% to 70.9%, trained directly 70.7% to 70.5%. (b) Distance of the pruned ensembles to the directly trained ones: -4.8 points before retraining, +0.3 after.](docs/figures/recovery.svg)

**Figure 2.** Retraining 4-member ensembles for 20 epochs, on validation data. (a) Accuracy before and after. Thick lines
are the mean, thin lines the three seeds. (b) How far the pruned ensembles are from the directly trained ones before their
extra training. Bars are the mean, circles the seeds. "After" is the best of the 20 epochs.

![Validation accuracy during 20 extra epochs. The pruned ensembles start near 66% and reach the directly trained ones within a few epochs.](docs/figures/retraining.svg)

**Figure 3.** Validation accuracy after each of the 20 extra epochs. Thick lines are the mean over three seeds, thin lines the
single seeds.

All numbers so far are in [docs/RESULTS.md](docs/RESULTS.md).

The same pruning experiment on LogicNets and PolyLUT gives the same picture. The next step is to see whether retraining closes
the gap for them too. The full plan is under [Next steps](docs/RESULTS.md#next-steps).

## 2. Install

You need a Mac or Linux machine with git and [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/VincentSchelstraete1/lut-ensemble-research.git
cd lut-ensemble-research
uv venv --python 3.10.20 .venv
source .venv/bin/activate
```

Install the packages. On a Mac, or without an NVIDIA GPU:

```bash
uv pip install -r docs/baseline/requirements-lock.txt
```

On Linux with an NVIDIA GPU, use this instead (about 2 GB):

```bash
uv pip install --require-hashes --index-strategy unsafe-best-match --extra-index-url https://download.pytorch.org/whl/cu117 -r docs/requirements-cuda.txt
```

Then, on either:

```bash
uv pip install --no-build-isolation --no-deps 'brevitas @ git+https://github.com/Xilinx/brevitas.git@67be9b58c1c63d3923cac430ade2552d0db67ba5'
uv pip install --no-build-isolation --no-deps -e .
```

The versions are old on purpose (PyTorch 1.13.1), so please don't upgrade them. Each time you open a new terminal, go to
this folder and run `source .venv/bin/activate` first.

## 3. Get the data

The models are trained on the [jet dataset on CERNBox](https://cernbox.cern.ch/s/jvFd5MoWhGs1l5v): 986,806 particle jets, each with 16
measurements and one of 5 classes. The file is 197 MB, so it isn't in the repo.

```bash
mkdir -p runs
curl -fL https://cernbox.cern.ch/s/jvFd5MoWhGs1l5v/download -o runs/jsc_cernbox.h5
```

## 4. Check that it works

This trains a tiny ensemble, prunes it and scores it. It takes about a minute.

```bash
lutens train --config configs/logicnets/s.yml --members 4 --seed 1101 --smoke --out runs/demo/ln4
lutens select --run runs/demo/ln4 --keep 2 --smoke --out runs/demo/prune
lutens explore runs/demo/prune
```

You should get a small table of accuracies around 20%. That is just guessing, because `--smoke` uses only 2,048 training
rows. If you see the table, your setup works.

## 5. Reproduce results

Train the NeuraLUT ensembles first: 1, 4, 8 and 16 members with three seeds each, so 12 runs. One at a time this takes
about 11 hours on an M4 Pro.

```bash
lutens queue plans/neuralut.yml --device cpu --jobs 3
```

On a GPU, use `--device cuda --gpus 0 --jobs 3` instead. You can stop with Ctrl-C and pick up later with the same command.
Add `--status` to see how far it is.

Next, prune the trained ensembles and score them. This takes a few minutes.

```bash
for s in 1101 1102 1103; do
  lutens select --run runs/baseline/neuralut-xs-n16-s$s --keep 4 8 --selectors accuracy greedy random --out runs/experiments/xs16-$s
  lutens select --run runs/baseline/neuralut-xs-n8-s$s --keep 4 --selectors accuracy greedy random --out runs/experiments/xs8-$s
  lutens select --run runs/baseline/neuralut-xs-n4-s$s --keep 4 --selectors accuracy --out runs/experiments/xs4-$s
  lutens select --run runs/baseline/neuralut-xs-n16-s$s --keep 4 --selectors exhaustive --out runs/exhaustive/xs16-$s
done
for e in runs/experiments/xs* runs/exhaustive/xs*; do lutens explore $e; done
```

Retrain the pruned ensembles for 20 epochs, and do the same with the directly trained ones to compare. These 6 runs take
just under an hour on an M4 Pro.

```bash
for s in 1101 1102 1103; do
  lutens finetune runs/experiments/xs16-$s --selector greedy --keep 4 --epochs 20 --learning-rate 0.0003 --out runs/finetune/greedy-$s
  lutens finetune runs/experiments/xs4-$s --selector unpruned --keep 4 --epochs 20 --learning-rate 0.0003 --out runs/finetune/direct-$s
done
```

Finally, redraw the figures in `docs/figures/`:

```bash
uv run --no-project --with matplotlib --with scipy python docs/figures/make.py
```

The numbers will be close to the ones above but not identical, since training differs slightly between machines.

## 6. Adding pruning methods

The pruning methods are in [`src/lutens/select/controls.py`](src/lutens/select/controls.py). Each one is a short function
that gets the trained ensemble's scores and returns which members to keep. To add one, write it in that file (or in a new
file in the same folder) and give it a name:

```python
@selector('lowest_loss')
def lowest_loss(p, k):
    """The k members with the lowest loss on their own."""
    return sorted(range(p.n_members), key=lambda i: p.loss([i]))[:k]
```

`k` is how many members to keep, and `p` holds what you can use to choose them:

| | |
|---|---|
| `p.n_members` | number of members, numbered from 0 |
| `p.scores` | output of every member for every jet and class, as a tensor `[rows, members, classes]` |
| `p.labels` | the correct class of every jet |
| `p.accuracy()` | accuracy of each member on its own |
| `p.loss([0, 3])` | cross-entropy loss of members 0 and 3 together |
| `p.costs` | estimated LUTs of each member |

Run it next to the existing methods by using its name:

```bash
lutens select --run runs/baseline/neuralut-xs-n16-s1101 --keep 4 8 --selectors lowest_loss greedy random --out runs/experiments/my-test
lutens explore runs/experiments/my-test
```

`select` picks the members and saves the choice. `explore` then scores that choice on data the method never saw, and
prints a table with accuracy, loss and estimated LUTs. Don't tune a method on the `explore` numbers, or they stop being a
fair test. You can also see the result on the Pruning page of the [dashboard](#8-dashboard).

For a fair comparison, look at three things: `random`, `greedy`, and an ensemble trained directly at the smaller size (the
`unpruned` row of `xs4` or `xs8`). Use all three seeds before trusting a difference. If a method looks good, retrain what it
kept with `lutens finetune`, as in section 5.

These are the commands you'll use most. `lutens COMMAND --help` lists the options.

| Command | What it does |
|---|---|
| `lutens train` | trains one ensemble |
| `lutens queue` | trains everything listed in a file from `plans/` |
| `lutens resume` | continues a run that was stopped |
| `lutens analyze` | shows how much the members agree and differ |
| `lutens select` | prunes with one or more methods |
| `lutens explore` | scores the pruned ensembles |
| `lutens finetune` | retrains a pruned ensemble |
| `lutens report` | puts several experiments in one table |
| `lutens cost` | estimates the LUTs of an ensemble |
| `lutens export` | writes an ensemble as Verilog |
| `lutens dashboard` | opens the dashboard |

You can add new ways of combining the members in `src/lutens/combine/`, and new architectures in `src/lutens/models/`. The
[developer guide](docs/DEVELOPER_GUIDE.md) has an example of each.

## 7. Pruning notebook

The notebook is the quickest way to try a pruning method. You write the method in a cell, and a few seconds later you see a
table and a graph comparing it with other methods and with training directly. Nothing gets trained.

It runs on your own computer, so you need the repo installed (section 2), the data (section 3) and the trained ensembles from
section 5. The 16-member ones are enough to start. Without the 4 and 8-member ones, the "trained directly" row is left out.

Make your own copy first. Git ignores the `runs/` folder, so your experiments don't end up in a commit.

```bash
mkdir -p runs/notebook
cp -n notebooks/pruning.ipynb runs/notebook/pruning.ipynb
```

Then open it in your browser:

```bash
uv run --no-project --python .venv/bin/python --with jupyterlab --with matplotlib --with numpy==1.26.4 jupyter lab runs/notebook/pruning.ipynb
```

1. Choose Run → Run All Cells. The first time takes a minute or two.
2. Write your method in the cell that starts with `@method`, and run the cell with Shift+Enter.
3. Put its name in the `compare([...])` line below and run that cell. Methods from `src/lutens/select/` work there by name
   too, for example `forward`.
4. Repeat steps 2 and 3 as often as you like. The last part of the notebook is the final test on the `explore` data, so leave
   that until the method is finished.

Inside a cell, import from the package by its full name, for example `from lutens.analyze import votes`. To keep a method,
copy it into `src/lutens/select/` and use `@selector('name')` instead of `@method`, as in section 6.

## 8. Dashboard

![Pruning page of the dashboard: accuracy against members kept for each method, and which of the 16 members greedy kept.](docs/figures/dashboard.png)

The dashboard shows training as it runs, and compares models and pruning methods. It reads the `runs/` folder and never
changes anything. You need [Node.js](https://nodejs.org) 20.19 or newer to build it once:

```bash
npm --prefix dashboard/web ci
npm --prefix dashboard/web run build
```

After that, this opens it in your browser:

```bash
lutens dashboard
```

## Troubleshooting

- `lutens: command not found`: run `source .venv/bin/activate`.
- The dataset isn't found: check that `runs/jsc_cernbox.h5` exists and that you are in the repo folder.
- An output folder already exists: results are never overwritten, so pick another `--out`. To continue a stopped run, use
  `lutens resume FOLDER`.
- The queue stops starting new runs: the code changed while it was running, usually because of a `git pull`. Start it again.

## Folders

| | |
|---|---|
| `src/lutens/` | the code of this project |
| `src/logicnets/`, `reference/`, `examples/` | original NeuraLUT, LogicNets and PolyLUT code. Please don't edit these, the tests compare against them. |
| `configs/`, `plans/` | model settings and lists of runs |
| `tests/` | run them with `python tests/run.py`, about 5 minutes |
| `docs/` | more detail on [hardware](docs/HARDWARE.md), [GPUs](docs/DEVICES.md) and everything else |

## Origins

This repository derives from LogicNets, Copyright (C) 2021 Xilinx, Inc, Apache License 2.0 ([LICENSE.txt](LICENSE.txt),
[AUTHORS.rst](AUTHORS.rst)), and includes work from [PolyLUT](https://github.com/MartaAndronic/PolyLUT),
[NeuraLUT](https://github.com/MartaAndronic/NeuraLUT) and the [AmigoLUT repo](https://github.com/oliviaweng/logicnets).
[docs/ORIGINS.md](docs/ORIGINS.md) lists where each part came from and what changed.

## Licence

Apache-2.0, see [LICENSE.txt](LICENSE.txt), [AUTHORS.rst](AUTHORS.rst) and [NOTICE.md](NOTICE.md).
