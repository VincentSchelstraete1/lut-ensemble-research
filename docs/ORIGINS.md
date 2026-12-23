# Origins

This repository derives from LogicNets, Copyright (C) 2021 Xilinx, Inc, Apache License 2.0
([LICENSE.txt](../LICENSE.txt), [AUTHORS.rst](../AUTHORS.rst)). PolyLUT and NeuraLUT are themselves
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

Commit numbers in this file, in the other documents and in experiment records refer to that full history, or to a
fuller local copy of it. [commit-map.txt](commit-map.txt) translates them to this repository. Old
training outputs, model files and examples that the project does not use are left out.

The tags `source/neuralut`, `source/logicnets` and `source/polylut` hold the imported sources, and `source/study`
the NeuraLUT study. The tests compare the frozen code with them.
