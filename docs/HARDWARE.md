# Hardware

| Step | Status |
|---|---|
| Estimated cost | works, checked against one real circuit |
| Verilog for full, pruned and mixed ensembles | works, verified in simulation |
| Job folders for Vivado, and reading the results | ready, tested with stand-ins for Vivado's commands |
| Synthesis, clock speed, measured cost | **not done.** No job has been run in Vivado yet |

## Export and verify

```bash
lutens export runs/my-run --keep-members 0 2 3 --out runs/rtl/my-run-k3
```

```bash
lutens simulate runs/rtl/my-run-k3
```

`export` writes `circuit.v`, `circuit.json` (checkpoint, ports, latency) and `cost.json`. `simulate` needs
Verilator (`brew install verilator`) and writes `verification.json`. Training runs are only read.

**Boundary.** Inputs are the already quantized codes, as in AmigoLUT. Outputs are one signed sum per class.
`--winner` adds the winning class one clock later. It is listed apart and never counted in the circuit cost.

**Numbers.** Signed codes and sums are two's complement. The sum has just enough bits for the lowest
possible value, so it cannot overflow: 2-bit codes need 4 bits for 3 members and 6 bits for 16.

**Timing.** One register before every layer of tables and one after the sum. Latency is 5 clocks for
NeuraLUT-XS, NeuraLUT-S and PolyLUT-XXS ensembles, and 8 for LogicNet-S and PolyLUT-XS, with a new input on
every clock. In a mixed ensemble, shallow members wait in extra registers.

**Refused.** Combiners other than sum and mean, and pools of separately trained runs. Their scores have
different scales, and how to align them in hardware is an open research choice.

## Synthesize, place and route

This computer has no Vivado, so a job is a folder that you copy to a machine that has it.

```bash
lutens vivado runs/rtl/my-run-k3 --clocks 1.0 1.5 2.0 --out runs/vivado/my-run-k3
```

There, inside the folder:

```bash
vivado -mode batch -source run.tcl
```

Copy the folder back, then:

```bash
lutens import runs/vivado/my-run-k3
```

The folder needs nothing else from this repository. Every clock target is a complete run. If one fails, the
others continue, and starting the script again repeats only what is missing. `import` prints estimate and
measurement side by side and writes one record per stage and target to `runs/hardware`, where the dashboard
finds it.

| Setting | Default | From |
|---|---|---|
| Part | `xcvu9p-flgb2104-2-i` | AmigoLUT, and the archived reports |
| Synthesis | `Flow_PerfOptimized_high`, out of context, **retiming on** | [vivadocompile.tcl](https://github.com/maltanar/oh-my-xilinx/blob/master/vivadocompile.tcl), which the original `synthesis.py` calls |
| Implementation | Vivado's defaults, up to routing | the same file |
| Clock target | 1 ns | the archived reports. Choose several for your own results |

We read today's version of that file. The version used for the archive in 2024 is not recorded, and neither is
the exact Vivado version of every published number. Use Vivado 2020.1 to repeat the archive, 2020.2 for the paper.

**`import` refuses** a changed design, script or constraint, reports of another design, part, clock or job, a
report that was not written after routing, and replacing an existing record by a different one.

**Fmax** is 1000 / (target − slack) of one run, not a frequency search. A failed hold check gives no Fmax. A
pulse-width limit below Fmax is noted. Out of context there are no pins and no limit of the clock network, so a
real design can be slower.

**Not known until the first real run:** whether every Tcl command behaves as expected in your Vivado version, and
whether its hierarchical report keeps the module borders. If it does not, the parts stay unknown and the complete
circuit is unaffected.

## The archived LogicNet-S

The authors' weights can be exported like a run of our own. Nothing else can be done with them: they come without
the rows they were trained on, so they are never scored.

```bash
lutens export reference/logicnets/archived/jscs_synth_test --out runs/rtl/archived-logicnet-s
```

```bash
lutens vivado runs/rtl/archived-logicnet-s --out runs/vivado/archived-logicnet-s
```

| | LUTs | Flip-flops | Fmax |
|---|---|---|---|
| Archived, synthesized | 245 | 270 | |
| Archived, placed and routed | 244 | 270 | 1,424 MHz |
| Our design, estimated | 248 | 270 | |
| Our design, Vivado | **not run** | | |

The two circuits contain the same logic, as far as it can be checked without Vivado. Our design needs 193, 16, 20
and 6 functions of 6, 5, 4 and 3 inputs. The archived report lists exactly 193, 16, 20 and 6 LUTs of those sizes.
Only the smallest differ: 13 functions of one or two inputs, where Vivado kept 10. So the reports do belong to the
checkpoint stored next to them, and the result to expect is about 245 LUTs.

## What the simulation proves

The RTL is compared with the trained floating-point network, not with the tables it was made from.

| Checked | How |
|---|---|
| Every member code and class sum | extreme and random inputs, and 4,096 real `checkpoint` rows |
| Quantization | real features go through the network's own quantizer, including saturated values |
| Every entry of every table | all addresses are driven |
| Signed sums without overflow | sums forced to both limits: 2 bits with 1 to 33 members, 3 and 4 bits with 3 to 16 |
| Pipeline timing | one input per clock, and only the declared latency fits |
| Reset | in the middle of a stream, every register |

`tests/test_rtl.py` also plants 14 bugs, such as swapped wires, an unsigned adder, a missing register or one
wrong table entry. All are caught.

**Circuits that passed**

| Trained weights | Circuits |
|---|---|
| NeuraLUT-XS, 100 epochs, sizes 1 and 4, three seeds | all 6 full, and size 4 pruned to 1, 2, 3 and 3 members |
| NeuraLUT-XS4, 300 epochs | full |
| The authors' LogicNet-S, PolyLUT-XXS and PolyLUT-XS, single networks | full |
| The authors' LogicNet-S with shared layers, 1 member | full |
| Smoke runs (short training) | NeuraLUT-XS 16, 11 of 16 and 5 of 8; LogicNet-S 4 and 3 of 4; PolyLUT-XXS 4 and 3 of 4; PolyLUT-XS 3 of 4 |
| Test models (seconds of training) | all five baselines with 3 and 1 members, 5, 7 and 9 members, and mixed NeuraLUT, LogicNets and PolyLUT |

**Not proved.** Random inputs cannot cover all 2^96 input combinations. No long LogicNets or PolyLUT
ensemble has been trained yet, and NeuraLUT-S has no trained checkpoint. Clock speed, real LUT counts,
power and the raw-input quantizer are outside the simulation.

## Three kinds of numbers

| Stage | Source | Available |
|---|---|---|
| `estimated` | formula over the trained network | yes: LUTs only |
| `synthesized` | Vivado report after synthesis | the archived circuit only |
| `placed_and_routed` | Vivado report after routing | the archived circuit only |

Every report has fields for LUTs, flip-flops, DSPs, BRAMs, latency, throughput and Fmax. A value that
is not known is `null`, never 0. `lutens cost` fills in LUTs only. With `--backend rtl` it also counts the
registers and clocks of the exported design.

**Circuit and parts.** The main numbers describe the complete circuit. `components`,
`component_flip_flops` and `members` explain it and must not be compared with circuits. Measured parts need
not add up to the measured whole, because a tool optimizes across them. `includes` and `excludes` say what
is counted. `lutens cost RUN --text` prints both blocks apart. In the dashboard, a part or a pruned circuit
never gets the accuracy of the full run.

## What the estimate counts

- Neurons that some output can reach. Vivado removes the rest.
- Each member's requantization of the shared input codes, and of its outputs to the common scale.
- An adder tree for the sum. The mean costs the same, since dividing all sums does not change the winner.
- Not counted: quantizing raw inputs, choosing the largest class. Registers only with `--backend rtl`.

**One check against a real circuit.** For the archived LogicNet-S checkpoint the estimate is 248 LUTs.
Its archived reports say 245 after synthesis and 244 after placement. Counting every neuron gives 330.
This is a single small network, so it does not show that the estimate is accurate for NeuraLUT, PolyLUT
or ensembles. The registers of our RTL for the same checkpoint are 270, exactly the number in the report.

**Expect overestimates for large neurons.** PolyLUT-XS with 4 members is estimated at 43,208 LUTs,
because the formula treats every table as random. Vivado can simplify learned tables a lot, by an
amount that differs between architectures. **Do not compare architectures on these estimates alone.**

## Problems found in the original code

The original files are unchanged. The new code avoids these:

| Original | Problem | Here |
|---|---|---|
| `lut_cost()` | fails for NeuraLUT and PolyLUT layers | works for all three |
| `lut_cost()` | counts neurons that nothing uses | counts reachable neurons |
| LUTCost formula | gives 0 LUTs for 4 input bits, fractions below 6 | one LUT per output bit up to 6 bits |
| `synthesis.py` | unreadable report values become 0 | stay unknown |
| `synthesis.py` | reports Fmax 0 when the timing slack is exactly 0 | computed normally |
| `vivadocompile.tcl` | does not check whether synthesis or routing succeeded | stops, and says which step failed |

## Why member costs do not add up to the ensemble cost

The combiner grows with the number of members, the input quantizer is shared, and Vivado can merge
logic across members. `member_luts` is therefore only a guide for selectors. Reported ensemble costs
come from the whole kept circuit.

For pools of separately trained checkpoints the circuit cost is unknown. They need one input encoder
each, and scores on different scales need multipliers or requantization before adding.

## Why the original exporters are not used

Run on small random models, with their files unchanged except where noted:

| Source | Ensembles with shared layers |
|---|---|
| NeuraLUT | writes the top level and the adder, but **no member circuits**, without an error |
| LogicNets | stops with an error: shared layers are not supported |
| PolyLUT | table code needs CUDA and fails for 1 member. Its Verilog writer, given our tables and accepting our layer class, writes a complete 3-member design (not simulated) |
| that writer, mixed architectures | writes wrong connections without an error: it assumes the depth and code width of the first member |
| `averaging_module_adder_tree` | stops with an error for 3, 5 and 6 members |

## Roadmap

1. **Tables.** Done.
2. **Verilog from tables.** Done: `hardware/circuit.py` and `verilog.py`, for all architectures.
3. **Bit-exact check.** Done: `hardware/simulate.py`.
4. **Reproduce a known circuit.** Job prepared, see above. Run it first: it shows whether the flow is right.
5. **Ensembles in Vivado.** One job per circuit, at several clock targets.
6. **Correct the estimator** with those results, per architecture.

Steps 4 to 6 need a machine with Vivado. For another tool, add a backend: see [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md), section 4.
