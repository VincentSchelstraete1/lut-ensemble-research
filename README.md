# LUT ensemble research

This repo aims to build on the research in the AmigoLUT paper,
[*Greater than the Sum of its LUTs*](https://doi.org/10.1145/3706628.3708874) by Weng et al. (FPGA '25). It
focuses on making ensembles of LUT-based neural networks smaller while keeping their accuracy, by pruning
members and improving how their outputs are combined.

The code started from the [AmigoLUT repo](https://github.com/oliviaweng/logicnets), which builds on LogicNets,
PolyLUT and NeuraLUT. See [Origins](#origins).

## Set up

Python 3.10. Exact versions matter: PyTorch 1.13.1 and one specific Brevitas commit.

```bash
uv venv --python 3.10.20 .venv && source .venv/bin/activate
```

```bash
grep -v '^#' docs/baseline/requirements-lock.txt | uv pip install -r -
```

```bash
uv pip install --no-build-isolation --no-deps 'brevitas @ git+https://github.com/Xilinx/brevitas.git@67be9b58c1c63d3923cac430ade2552d0db67ba5'
```

```bash
uv pip install --no-build-isolation --no-deps -e .
```

For an NVIDIA GPU see [docs/DEVICES.md](docs/DEVICES.md).

**Dataset.** The commands look for the CERNBox jet file at `--data`, then `$LUTENS_JSC_CERNBOX`, then
`runs/jsc_cernbox.h5` (a link is fine). Its SHA-256 is checked on every read. Download instructions:
[docs/baseline/REPRODUCIBILITY.md](docs/baseline/REPRODUCIBILITY.md), section 2.

## Try it

`--smoke` uses 2,048 training rows. It tests the pipeline, and its accuracies mean nothing.

```bash
lutens train --config configs/logicnets/s.yml --members 4 --seed 1101 --smoke --out runs/demo/ln4
```

```bash
lutens select --run runs/demo/ln4 --keep 2 --smoke --out runs/demo/prune
```

```bash
lutens explore runs/demo/prune
```

## Watch it in the browser

```bash
lutens dashboard
```

This shows live training, comparisons and pruning results. It only reads files, and only this computer can
open it. The first time, it prints how to build the pages. Options and folders: [dashboard/README.md](dashboard/README.md).

## Where things are

| Path | Contents |
|---|---|
| `src/lutens/` | the framework |
| `src/logicnets/` | NeuraLUT library, frozen. A test fails if it changes. |
| `examples/jet_substructure/` | the original NeuraLUT study code (`study.py`), frozen and still runnable |
| `reference/` | unmodified LogicNets and PolyLUT sources, archived configs, a few trained weights |
| `configs/`, `protocols/` | baseline models; row-split manifests |
| `tests/` | `python tests/run.py` |
| `dashboard/` | local read-only pages to follow and compare experiments, see [its guide](dashboard/README.md) |

| Guide | Read it to |
|---|---|
| [RUNNING.md](docs/RUNNING.md) | train baselines, with run times |
| [DEVELOPER_GUIDE.md](docs/DEVELOPER_GUIDE.md) | add a model, pruning method, combiner or hardware backend |
| [COMPATIBILITY.md](docs/COMPATIBILITY.md) | use existing NeuraLUT runs |
| [DISCREPANCIES.md](docs/DISCREPANCIES.md) | see where paper, archive and this project differ |
| [HARDWARE.md](docs/HARDWARE.md) | understand cost estimates and the RTL plan |
| [STATUS.md](docs/STATUS.md) | see what is verified, uncertain and next |

## Origins

This repository derives from LogicNets, Copyright (C) 2021 Xilinx, Inc, Apache License 2.0
([LICENSE.txt](LICENSE.txt), [AUTHORS.rst](AUTHORS.rst)). PolyLUT and NeuraLUT are themselves
derivative works of LogicNets under the same licence, and the AmigoLUT ensemble code was developed
in branches of the same project. Original file headers are kept.

| Path | Origin | Changed here? |
|---|---|---|
| `src/logicnets/`, `examples/`, `evidence/` | commit `f8970781`, which descends from NeuraLUT `3eaeb444` | no |
| `reference/logicnets/` | LogicNets branch, commit `26260fb3` | no, moved only |
| `reference/polylut/` | PolyLUT branch, commit `6ca2a186` | no, moved only |
| `src/lutens/models/member.py` | restructured from the three `models.py` files | yes |
| `src/lutens/models/ensemble.py` | restructured from the three `ensemble.py` files | yes |
| `src/lutens/models/polylut.py` | port of the PolyLUT neuron | yes: device handling, shared table code |
| `src/lutens/data.py`, `train.py`, `metrics.py`, `select/controls.py` | restructured from `examples/jet_substructure/` | yes |

The first commit holds the existing code as it was imported. Its authors, and who wrote which line, are in the full
history: [oliviaweng/logicnets](https://github.com/oliviaweng/logicnets), and the original projects
[LogicNets](https://github.com/Xilinx/logicnets), [PolyLUT](https://github.com/MartaAndronic/PolyLUT) and
[NeuraLUT](https://github.com/MartaAndronic/NeuraLUT).

Commit numbers in this file, in the documents and in experiment records refer to that full history, or to a
fuller local copy of it. [docs/commit-map.txt](docs/commit-map.txt) translates them to this repository. Old
training outputs, model files and examples that the project does not use are left out.

The tags `source/neuralut`, `source/logicnets` and `source/polylut` hold the imported sources, and `source/study`
the NeuraLUT study. The tests compare the frozen code with them.

## Licence

Apache-2.0, see [LICENSE.txt](LICENSE.txt), [AUTHORS.rst](AUTHORS.rst) and [NOTICE.md](NOTICE.md).
