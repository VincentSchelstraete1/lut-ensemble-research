# Hardware costs

Nothing in this project has been synthesized yet. There is no Vivado and no Verilog simulator on this
machine. `lutens cost` gives **estimates**.

## Three kinds of numbers

| Stage | Source | Available |
|---|---|---|
| `estimated` | formula over the trained network | yes: LUTs only |
| `synthesized` | Vivado report after synthesis | reader only |
| `placed_and_routed` | Vivado report after routing | reader only |

Every report has fields for LUTs, flip-flops, DSPs, BRAMs, latency, throughput and Fmax. A value that
is not known is `null`, never 0. The estimator fills in LUTs and nothing else.

## What the estimate counts

- Neurons that some output can reach. Vivado removes the rest.
- Each member's requantization of the shared input codes, and of its outputs to the common scale.
- An adder tree for the sum. The mean costs the same, since dividing all sums does not change the winner.
- Not counted: quantizing raw inputs, choosing the largest class, registers.

**One check against a real circuit.** For the archived LogicNet-S checkpoint the estimate is 248 LUTs.
Its archived reports say 245 after synthesis and 244 after placement. Counting every neuron gives 330.
This is a single small network, so it does not show that the estimate is accurate for NeuraLUT, PolyLUT
or ensembles. It assumes that the reports belong to the checkpoint stored next to them.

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

## Why member costs do not add up to the ensemble cost

The combiner grows with the number of members, the input quantizer is shared, and Vivado can merge
logic across members. `member_luts` is therefore only a guide for selectors. Reported ensemble costs
come from the whole kept circuit.

For pools of separately trained checkpoints the circuit cost is unknown. They need one input encoder
each, and scores on different scales need multipliers or requantization before adding.

## State of Verilog generation

| Source | Members | Shared layers and sum |
|---|---|---|
| NeuraLUT | commented out in `ensemble_to_verilog_module` | present |
| LogicNets | present | missing |
| PolyLUT | present | present: best starting point |

None of these ensemble exporters has been run or verified here.

## Roadmap

1. **Tables.** Done: lookup tables equal the network's outputs exactly, for all five configurations.
2. **Verilog from tables.** One generator for all architectures, since after step 1 every neuron is just
   a table. Start from the PolyLUT exporter. Emit only the kept members.
3. **Bit-exact check.** Simulate the Verilog with Verilator or Icarus on real and random inputs, and
   compare every member code and sum with the Python tables. Only then set `functionally_verified`.
4. **Reproduce a known circuit.** Synthesize the archived LogicNet-S and compare with its reports
   (Vivado 2020.1, 244 LUTs, 270 flip-flops, Fmax 1,424 MHz).
5. **Ensembles in Vivado.** Paper settings: Vivado 2020.2, part `xcvu9p-flgb2104-2-i`, strategy
   `Flow_PerfOptimized_high`, out-of-context. Record routed results at several clock targets.
6. **Correct the estimator** with those results, per architecture.

Steps 2 and 3 need only free tools. Steps 4 and 5 need a machine with Vivado. Each step becomes a
backend: see [DEVELOPER_GUIDE.md](DEVELOPER_GUIDE.md), section 4.
