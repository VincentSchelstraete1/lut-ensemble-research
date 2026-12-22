# Developer guide

How to add a model architecture, a pruning method, a combiner and a hardware backend.
Each one is a single new file in the matching folder, which is found automatically.
`tests/test_guide.py` runs the Python examples below, so they work as printed. They are
illustrations: none of them is part of the package.

## How an experiment flows

```
configs/*.yml ── train ──> run directory (run.json, best.pt, epochs.jsonl)
                                │  scores.py: every member's score for every row of a role
                                ▼
     select role ──> selector picks members ──┐
     combine role ─> combiner is fitted ──────┴─> selection.json + hash lock
                                                        │
     explore role ─────────────────────────────> exploration.json ──> report
```

| File | Job |
|---|---|
| `config.py` | baseline YAML → complete run configuration |
| `data.py` | row roles, dataset reading, refusal of held-out rows |
| `models/member.py` | the layer stack all three architectures share |
| `models/ensemble.py` | shared input/output layers, `keep()` for physical pruning |
| `train.py`, `runs.py` | training loop; opening and verifying runs, old ones included |
| `scores.py` | member score files, compatibility checks, pools |
| `select/`, `combine/`, `hardware/` | the extension points |
| `experiment.py` | freeze, then measure |
| `finetune.py` | train the members of a frozen choice further, as a new run |

## 1. Add a pruning method

A selector gets a `Problem` and returns the positions of the `k` members to keep.

| `p.` | Contents |
|---|---|
| `scores`, `codes` | `[rows, members, classes]`, as floats and as exact integers |
| `labels` | `[rows]` |
| `members` | one dict per member: architecture, seed, scale, bits, checkpoint |
| `costs` | estimated LUTs per member, `None` where unknown |
| `logits(ids)`, `loss(ids)` | combined scores and cross-entropy of a subset |
| `accuracy()` | tie-split accuracy of each member alone |
| `circuit_cost(ids)` | estimated LUTs of the whole pruned circuit, or `None` |

```python
# src/lutens/select/least_redundant.py
from . import selector


@selector('least_redundant')
def least_redundant(p, k):
    """Repeatedly drop the member that agrees most with the others."""
    votes = p.scores.argmax(-1)              # [rows, members]
    keep = list(range(p.n_members))
    while len(keep) > k:
        v = votes[:, keep]
        agree = (v[:, :, None] == v[:, None, :]).float().mean(0)
        keep.pop(int(agree.sum(1).argmax()))
    return keep
```

```bash
lutens select --run runs/my-run --keep 2 --selectors least_redundant greedy random --out runs/my-experiment
```

Rules:

- Return exactly `k` distinct positions. The framework checks this.
- Be repeatable. Take a `seed` argument if you need randomness: `def f(p, k, seed=0)`, used as
  `f:seed=3`. All options are integers.
- `p` only holds `select` rows. Do not load other data inside a selector.
- For cost-aware methods, handle `None`. It means unknown, not free.
- Members were trained together, so accuracy alone says little about a member's value in the sum.

## 2. Add a combiner

`combine` turns `[rows, members, classes]` into `[rows, classes]`. An optional `fit` learns
parameters. The framework calls `fit` once per frozen member set, on `combine` rows only, and stores
the result with the selection. So "stacking without pruning" and "stacking after pruning" are the
`unpruned` row and the other rows of the same experiment.

```python
# src/lutens/combine/accuracy_weighted.py
import math

from ..metrics import tie_split_accuracy
from . import Combiner, register


def fit(scores, labels, members):
    """Textbook weighted voting: log-odds of each member's own accuracy."""
    a = tie_split_accuracy(scores, labels).clamp(.01, .99)
    return dict(weights=[math.log(v / (1 - v)) for v in a.tolist()])


def combine(scores, params, members):
    return (scores * scores.new_tensor(params['weights']).view(1, -1, 1)).sum(1)


register(Combiner('accuracy_weighted', combine, fit=fit))
```

```bash
lutens select --run runs/my-run --keep 2 --selectors greedy --combiner accuracy_weighted --out runs/weighted
```

Selectors still optimize the plain sum (`--select-with sum`), because fitting weights on `select`
rows would mix two roles. `luts` was not given above, so the circuit cost is reported as unknown.
Pass `luts=function(members, classes)` once you have a circuit in mind.

**Mixed architectures.** Every member keeps its own `scale`, `offset` and `bits`. The plain sum adds
the scores as they are, so a member with a larger scale counts more. Class order is checked when
members are pooled. Normalizing, requantizing or weighting scores is a combiner's job.

## 3. Add a model architecture

An architecture is a function `build(spec, output_bits)` that returns one member network, mapping
`[rows, input_length]` to quantized `[rows, output_length]` scores. If your network is a stack of
sparse layers, `LayeredMember` does everything except the neuron:

```python
# src/lutens/models/tanhlinear.py
import torch
import torch.nn as nn
from torch.nn.parameter import Parameter

from logicnets.nn import FeatureMask, SparseLinearNeq

from . import Architecture, register
from .member import LayeredMember


class TanhNeuron(SparseLinearNeq):
    """tanh(gain * inputs) through a linear unit. Inherits only the lookup-table methods."""

    def __init__(self, n_in, n_out, fan_in, input_quant, output_quant, first, gain):
        nn.Module.__init__(self)
        self.in_features, self.out_features, self.fan_in, self.gain = n_in, n_out, fan_in, gain
        self.imask = Parameter(FeatureMask(n_in, n_out, fan_in, gpu=False), requires_grad=False)
        self.weight = Parameter(torch.randn(n_out, fan_in) / fan_in ** .5)
        self.input_quant, self.output_quant = input_quant, output_quant
        self.apply_input_quant, self.apply_output_quant = first, True
        self.is_lut_inference, self.neuron_truth_tables = False, None

    def forward(self, x):
        if self.is_lut_inference:
            return self.lut_forward(x)
        x = self.input_quant(x) if self.apply_input_quant else x
        x = (torch.tanh(self.gain * x[:, self.imask]) * self.weight).sum(-1)
        return self.output_quant(x) if self.apply_output_quant else x

    def forward_to_fill_luts(self, x):
        """Every neuron sees the same [states, fan_in] rows."""
        x = (torch.tanh(self.gain * x.unsqueeze(1)) * self.weight).sum(-1)
        return self.output_quant(x) if self.apply_output_quant else x


def build(spec, output_bits):
    def neuron(n_in, n_out, fan_in, input_quant, output_quant, first):
        return TanhNeuron(n_in, n_out, fan_in, input_quant, output_quant, first, spec['gain'])

    return LayeredMember(spec, output_bits, neuron)


register(Architecture('tanhlinear', build, keys=('gain',)))
```

Then add `configs/tanhlinear/xs.yml` (copy an existing file, set `architecture: tanhlinear` and
`gain`). Training, score files, pruning, mixed pools and cost estimates work without other changes.

Checklist:

1. Create tensors on the CPU and never call `.cuda()`. The framework moves the model.
2. Draw random numbers only from the global torch and numpy generators.
3. Outputs must be `scale * code`. The hybrid layout adds the common quantizer itself.
4. Compare with the original implementation, as `tests/test_originals.py` does.
5. If there is no truth-table code, leave out `lut_forward`. Only `use_tables` needs it.

**Networks that are not layer stacks (for example DWN).** Write your own `nn.Module` and pass
`describe=` to `Architecture`: a function returning one `LayerInfo` per layer, or `None` if LUT cost
cannot be estimated yet. Two open questions for DWN: it normally encodes inputs as thermometer bits,
which would replace or follow the shared 6-bit input quantizer, and its popcount outputs need more
bits than the 2-bit common output. Both change the baseline and are research decisions.

The `single` layout reads the output scale from `module_list[-1]`. A network without it can be used
in the `hybrid` layout, or needs its own `score_format`.

## 4. Add a hardware backend

A backend is a function `(model, positions, combiner) -> HardwareReport`. Leave out every number you
do not have: it stays `None`.

```python
# src/lutens/hardware/finished_build.py
import os
from pathlib import Path

from . import backend
from .vivado import read_reports


@backend('finished_build')
def finished_build(model, positions, combiner):
    """Read reports that you produced elsewhere, from $LUTENS_BUILD."""
    d = Path(os.environ['LUTENS_BUILD'])
    return read_reports(d / 'utilization_placed.rpt', d / 'timing_routed.rpt')
```

```bash
LUTENS_BUILD=build/xs4 lutens cost runs/my-run --backend finished_build
```

- `stage` says how a number was obtained: `estimated`, `synthesized` or `placed_and_routed`.
- `scope='component'` marks parts. Do not add parts up and call the result a circuit.
- Set `functionally_verified=True` only after `lutens simulate` passed for exactly that `circuit.v`.
- A new architecture needs no RTL code, as long as its neurons offer the lookup-table methods.

See [HARDWARE.md](HARDWARE.md) for the plan towards RTL and Vivado.

## 5. Fine-tune a pruned ensemble

`fit` trains any model in place, so no extra machinery is needed:

```python
from lutens.data import load
from lutens.models.ensemble import seed_all
from lutens.runs import open_run
from lutens.train import fit


def fine_tune(run_path, positions, epochs, out, seed=1, smoke=False):
    run = open_run(run_path)
    small = run.model().keep(positions)      # a physically smaller network
    data = load('jsc-cernbox-v2', ['train', 'checkpoint'], smoke)
    seed_all(seed)
    out.mkdir(parents=True)
    fit(small, dict(run.config['training'], epochs=epochs), data['train'], data['checkpoint'], out)
    return small
```

Give the directly trained small ensemble the same total budget, or the comparison is unfair. This
writes `best.pt` and `epochs.jsonl` but no `run.json`. A command that records the parent checkpoint
is worth adding when you start this experiment.

## Tests

```bash
python tests/run.py
```

`-k NAME` runs only matching classes. Add tests for a new method next to `tests/test_scores.py`,
which has a generator for synthetic member scores (`fake`).
