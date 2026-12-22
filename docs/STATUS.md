# Status · 2026-12-22

## Verified software behaviour (CPU, Apple M4 Pro)

| Claim | Evidence |
|---|---|
| All five ported models equal the originals bit for bit: initial weights, gradients, five training steps, outputs | `test_originals.py`, which runs the unmodified originals beside the port |
| Archived trained weights load and give the same outputs (LogicNet-S, PolyLUT-XXS, PolyLUT-XS) | `test_originals.py` |
| Lookup tables equal the networks | `test_originals.py` |
| `lutens train` equals `study.py` for NeuraLUT, and existing runs reproduce | [COMPATIBILITY.md](COMPATIBILITY.md) |
| Pruned networks give the same scores as cached subsets | `test_scores.py`, `test_pipeline.py` |
| Changed, mismatched or held-out data is refused | `test_data.py`, `test_scores.py`, `test_pipeline.py` |
| Killed runs continue to byte-identical results, on the CPU. Queued runs survive failures and interruptions | `test_queue.py`, [DEVICES.md](DEVICES.md) |
| Exported Verilog equals the trained networks in simulation: full, pruned and mixed ensembles | `test_rtl.py`, [HARDWARE.md](HARDWARE.md) |
| Vivado job folders: the script runs all steps and retries failed ones, and foreign or changed results are refused. **Only with stand-ins for Vivado's commands** | `test_vivado_job.py` |
| The archived LogicNet-S rebuilt from its weights has the same logic functions and registers as in its Vivado report | `test_vivado_job.py`, [HARDWARE.md](HARDWARE.md) |
| Member analysis equals slow, obvious recalculations and the pruning tool. It opens `select` rows only | `test_stats.py` |
| Intervals, exact tests and adjustments equal SciPy or known answers. Three seeds are never called supported | `test_stats.py`, [ANALYSIS.md](ANALYSIS.md) |
| The tests can fail: seven deliberate bugs were all caught, one of them only after a test was strengthened | done by hand |

The archived-weight comparison used synthetic inputs. Published accuracies were not recomputed, because
that would need the final test rows.

## Reproduced accuracy

**None yet against the paper.** The one full-length result is NeuraLUT-XS4, 300 epochs, one seed, on the
checkpoint role: see [baseline/BUDGET.md](baseline/BUDGET.md). LogicNets and PolyLUT have only had smoke
runs, whose accuracies mean nothing.

## Hardware

**Nothing of ours has been through an FPGA tool.** Jobs for Vivado can be written, but none has been run. LUT counts are estimates, checked against one real circuit. The Verilog
is verified in simulation only, so clock speed is unknown. See [HARDWARE.md](HARDWARE.md).

## Not verified

1. **CUDA.** The code, tests and [setup guide](DEVICES.md) exist but have never run on a GPU.
2. **100 epochs** for LogicNets and PolyLUT, and for sizes other than N=4. The archive used 1,000.
3. **PolyLUT-XS** structure: the paper's table and the archive disagree.
4. **Member output bits**: the paper says 2, the archive 3 or 4. The archive is followed.
5. **Synthesis** of any exported circuit. Clock speed, real LUT counts and power are unknown.
6. **Mixed architectures** in one jointly trained ensemble build, train and prune correctly in small
   tests. Nothing is known about their accuracy.
7. **Final evaluation** has no code, on purpose. It needs a written plan first.

8. **Seed comparisons of pruning strategies** on real data. No full-length ensemble has been pruned yet, so
   those tables have only been filled by smoke runs and tests.

Explore rows are reused across experiments, so choosing methods by explore results gradually becomes
optimistic. The final comparison should use untouched rows, once.

## Next steps

1. Check the 100-epoch budget for LogicNet-S (0.6 h) and PolyLUT-XXS (4 h). Commands: [RUNNING.md](RUNNING.md).
2. Run the baseline matrices: 11 h NeuraLUT-XS, 4 h LogicNet-S, 29 h PolyLUT-XXS.
3. Follow [DEVICES.md](DEVICES.md) on a GPU machine before starting PolyLUT-XS.
4. Compare pruned with directly trained ensembles, using the existing controls. If random subsets do as
   well as greedy ones, member choice matters little, and that should shape the pruning research.
5. Ask the AmigoLUT authors about items 3 and 4.
6. Run the prepared job for the archived LogicNet-S in Vivado, then `lutens import` it. See [HARDWARE.md](HARDWARE.md).

## Decisions for you

- Which clock targets to use for all ensembles. Every target is a complete Vivado run.
- Which rule decides the budget for LogicNets and PolyLUT? Fix it before looking at the runs.
- Whether PolyLUT-XS follows the archive (now) or the paper's table.
- How scores of different architectures are put on one scale: that is part of your combiner research.
