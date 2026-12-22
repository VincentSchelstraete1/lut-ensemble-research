# LUT ensemble research

Train, prune and combine ensembles of LUT-based neural networks (NeuraLUT, LogicNets and PolyLUT)
behind one interface, using the AmigoLUT layout: a shared input quantizer, small member networks, a
common output quantizer, and a sum.

Status: research code. The models are verified against the original implementations. No accuracy
from the AmigoLUT paper has been reproduced yet, and no FPGA result has been measured here. See
[docs/STATUS.md](docs/STATUS.md).

## Set up

The history holds large old build outputs. This checkout leaves out `output/`, `docker/` and unused
examples with git's sparse checkout. For a new clone, use `git clone --no-checkout`, then:

```bash
git sparse-checkout set --no-cone '/*' '!/output/' '!/docker/' '!/examples/*' '/examples/jet_substructure/' '/examples/mnist/*.py' '/examples/mnist/averaging_xs_1/w16_ensemble_size4_smaller_fanin/' && git checkout main
```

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

## Try it (under a minute)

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

This shows live training, comparisons and pruning results. It only reads files, and only this computer can open it. The first time, it
prints how to build the pages. Options and folders: [dashboard/README.md](dashboard/README.md).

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

## Licence and origins

Apache-2.0, see [LICENSE.txt](LICENSE.txt), [AUTHORS.rst](AUTHORS.rst) and [NOTICE.md](NOTICE.md).
