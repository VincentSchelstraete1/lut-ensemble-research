# Origins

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

The git history contains all three source lines, tagged `source/neuralut`, `source/logicnets`,
`source/polylut` and `source/study`. For line authorship use the original path, for example
`git blame source/polylut -- src/logicnets/nn.py`.
