# Baseline configurations

One file per published model. `model` keys keep the names used in the archived `hparams.yml`
files, so they can be compared directly (`tests/test_configs.py` does this). Two names are easy
to misread:

- `shared_output_bitwidth`: bits of each **member's** output.
- `output_bitwidth`: bits after the **common** output quantizer, or of the plain network's output
  with `--layout single`.

`training.archived_epochs` is what the authors used. It is not a default: `lutens train` makes
you pass `--epochs`, so a budget is always a deliberate choice.
