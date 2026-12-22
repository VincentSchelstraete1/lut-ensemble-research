# Paper, archive and this project

"Paper" is AmigoLUT. "Archive" is the configuration and score files in the source branches. Structure
means layers, fan-in and bits.

## Models (jet task)

| Model | Structure: paper Table 3 vs archive | Member output bits: paper / archive | Used here |
|---|---|---|---|
| NeuraLUT-XS, -S | same | 2 / 3 | archive |
| LogicNet-S | same | 2 / 4 | archive |
| PolyLUT-XXS | same | 2 / 3 | archive |
| PolyLUT-XS | **different** | 2 / 4 | archive, labelled "archived XS" |

- **Member output bits.** The archive quantizes members to 3 or 4 bits, then to a common 2 bits. The
  table may describe the common quantizer. Unconfirmed.
- **PolyLUT-XS.** Table 3 prints the XXS structure for XS. The archive has layers 128, 128, 128, 64, 5
  with 5-bit inputs, and a 3-bit common output. Probably a table error. Only the authors can confirm.
- **LogicNet-M and -L** appear in figures but not in Table 3. Their archived configurations are in
  `reference/logicnets/archived/`.

## Published numbers to compare with

- Table 4 lists **no** LogicNets or PolyLUT jet ensembles. For those, the targets are the archived
  scores below and points read from figures.
- The archived scores are the authors' test accuracies. They are single runs, mostly one seed.
- NeuraLUT-XS16: the paper says 72.9%, the archived run 72.72%. The archived LogicNet-S N=16 run
  scored 72.91%. That could be a coincidence.

| Archived accuracy, % | N=1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| LogicNet-S | | 71.28 | 72.02 | 72.49 | 72.91 | 73.41 |
| PolyLUT-XXS | | 69.89 | 71.48 | 72.12 | 72.67 | |
| PolyLUT-XS (archived) | | 74.07 | 74.40 | 74.63 | | |

## Training

| | Originals | Here |
|---|---|---|
| Epoch chosen on | training set (LogicNets, PolyLUT), **test set** (NeuraLUT) | separate `checkpoint` role |
| Training rows | 789,444 | 625,604, the rest are other roles |
| Accuracy | argmax, ties go to the lowest class | ties share credit, argmax also recorded |
| Epochs | 1,000 | explicit choice, no default |
| Batch order | global generator | own generator, equal at every ensemble size |
| Device | CUDA | CPU, or CUDA once verified |
| Combining | archive sums, paper says average | sum; the mean predicts the same class but trains differently |

So accuracies here should not be expected to equal the archived ones exactly.

## Behaviour that looks odd but is preserved

- BatchNorm scales **are** weight-decayed in LogicNets, although the code intends to exclude them. It
  looks for `bn` in parameter names, and they are called `pre_transforms.N.weight`.
- PolyLUT draws its weights twice and an unused linear layer first. Skipping that would change the
  initial weights for a given seed.
- NeuraLUT configurations list `input_dropout: 0.001`, but the NeuraLUT code never reads it. PolyLUT
  does. Its masks come from the global generator, so they differ between ensemble sizes and devices.
