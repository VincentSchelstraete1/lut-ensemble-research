"""Compare exported Verilog with the trained network, bit for bit, in Verilator.

Expected values come from the floating-point network itself, not from the lookup tables. Checked:
  codes     every member code of every input, and with them quantization and wiring
  sums      every signed class sum, at the declared width
  timing    a new input on every clock, answers exactly `latency` edges later
  reset     a reset in the middle of a stream clears it, and later inputs are right again
  tables    every entry of every table, by driving all addresses
Timing here means clock cycles. Whether a real FPGA reaches a clock frequency needs Vivado.
"""
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from .verilog import table_modules, test_bench, verilog

MAIN = r'''
#include "Vbench.h"
#include "verilated.h"
#include <cstdio>
#include <cstring>
#include <vector>
// Each cycle: 1 byte reset, 4 bytes address, then x. Outputs are read just before the clock edge.
int main(int argc, char** argv) {
    VerilatedContext context;
    context.randReset(2);   // registers start with random values, so a missing reset is noticed
    context.randSeed(1);
    Vbench top{&context};
    FILE* in = fopen(argv[1], "rb"); FILE* out = fopen(argv[2], "wb");
    if (!in || !out) return 2;
    std::vector<unsigned char> row(5 + NX);
    while (fread(row.data(), 1, row.size(), in) == row.size()) {
        unsigned address; memcpy(&address, &row[1], 4);
        top.rst = row[0]; top.address = address; memcpy(&top.x, &row[5], NX);
        top.clk = 0; top.eval();
        fwrite(&top.sums, 1, NS, out); fwrite(&top.winner, 1, 1, out);
        fwrite(&top.codes, 1, NC, out); fwrite(&top.tables, 1, NT, out);
        top.clk = 1; top.eval();
    }
    return fclose(out) ? 2 : 0;
}
'''
RESET_AT = 40   # cycle of the reset in the middle of the stream


def tool():
    path = shutil.which('verilator')
    if not path:
        raise RuntimeError('Verilator is not installed. On a Mac: brew install verilator')
    return path


def version():
    return subprocess.check_output([tool(), '--version'], text=True).strip()


def pack(values, bits):
    """[rows, items] integers -> [rows, bytes], item 0 in the lowest bits, two's complement."""
    v = np.asarray(values).astype(np.int64)
    planes = (v[:, :, None] >> np.arange(bits)) & 1
    return np.packbits(planes.reshape(len(v), -1).astype(np.uint8), axis=1, bitorder='little')


def unpack(raw, bits, items):
    planes = np.unpackbits(raw, axis=1, bitorder='little')[:, :bits * items].reshape(len(raw), items, bits)
    return (planes.astype(np.int64) << np.arange(bits)).sum(2)


def unsigned_to_signed(v, bits):
    return np.where(v >= 2 ** (bits - 1), v - 2 ** bits, v)


def run(circuit, x, reset, source=None, jobs=2):
    """Simulate one input per cycle. Returns the outputs seen in every cycle, before its clock edge."""
    tables = table_modules(circuit)
    c, k = circuit.classes, len(circuit.members)
    size = lambda bits: (bits + 7) // 8
    nx, ns = size(circuit.features * circuit.in_bits), size(c * circuit.sum_bits)
    nc, nt = size(k * c * circuit.code_bits), size(sum(l.out_bits for _, l, _ in tables))
    cycles = np.arange(len(x)) % 2 ** max(l.address_bits for _, l, _ in tables)
    rows = np.concatenate([np.asarray(reset, np.uint8)[:, None],
                           cycles.astype('<u4').view(np.uint8).reshape(-1, 4), pack(x, circuit.in_bits)], 1)
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / 'circuit.v').write_text(verilog(circuit) if source is None else source)
        (d / 'bench.v').write_text(test_bench(circuit))
        (d / 'main.cpp').write_text(MAIN)
        flags = f'-DNX={nx} -DNS={ns} -DNC={nc} -DNT={nt} -O1'
        # -Wall turns width mismatches, latches and undriven signals into errors.
        p = subprocess.run([tool(), '--cc', '--exe', '--build', '-j', str(jobs), '-Wall', '-Wno-DECLFILENAME',
                            '-Wno-UNUSEDSIGNAL', '--x-initial', 'unique', '--top-module', 'bench', '-CFLAGS', flags,
                            '--Mdir', str(d / 'obj'), 'circuit.v', 'bench.v', 'main.cpp'],
                           cwd=d, capture_output=True, text=True)
        if p.returncode:
            raise ValueError('Verilator rejects the circuit:\n' + (p.stderr or p.stdout)[-3000:])
        rows.tofile(d / 'in.bin')
        subprocess.run([d / 'obj/Vbench', d / 'in.bin', d / 'out.bin'], check=True, capture_output=True)
        raw = np.fromfile(d / 'out.bin', np.uint8).reshape(len(x), ns + 1 + nc + nt)
    at = np.cumsum([ns, 1, nc])
    sums = unsigned_to_signed(unpack(raw[:, :at[0]], circuit.sum_bits, c), circuit.sum_bits)
    codes = unsigned_to_signed(unpack(raw[:, at[1]:at[2]], circuit.code_bits, k * c), circuit.code_bits).reshape(-1, k, c)
    bits = np.unpackbits(raw[:, at[2]:], axis=1, bitorder='little')
    return dict(sums=sums, winner=raw[:, at[0]].astype(int), codes=codes, tables=bits)


def check(circuit, x, expected, source=None, jobs=2):
    """Simulate `x` (signed input codes) and compare with `expected` member codes from the network.

    Raises ValueError at the first kind of difference. Returns what was checked.
    """
    x, expected = np.asarray(x), np.asarray(expected)
    longest = max(2 ** l.address_bits for _, l, _ in table_modules(circuit))
    latency, n = circuit.latency, len(x)
    if n < 2 * RESET_AT or len(expected) != n:
        raise ValueError(f'Use at least {2 * RESET_AT} inputs, with one expected row each')
    # One reset, `n` inputs in a row, then idle cycles until every table address was driven.
    reset_end = RESET_AT + 1
    cycles = max(reset_end + n + latency + 2, longest)
    stream, reset = np.zeros((cycles, circuit.features), np.int64), np.zeros(cycles, np.uint8)
    stream[:RESET_AT] = x[-RESET_AT:]
    stream[reset_end:reset_end + n] = x
    reset[RESET_AT] = 1
    got = run(circuit, stream, reset, source, jobs)

    def compare(name, seen, want, delay):
        for shift, start, rows in ((delay, 0, want[-RESET_AT:][:RESET_AT - delay]), (delay, reset_end, want)):
            part = seen[start + shift:start + shift + len(rows)]
            bad = np.argwhere(part != rows)
            if len(bad):
                raise ValueError(f'{name}: {len(bad)} wrong values, first at input {bad[0][0]}, position {bad[0][1:]}: '
                                 f'RTL {part[tuple(bad[0])]}, network {rows[tuple(bad[0])]}')
        for other in (delay - 1, delay + 1):   # the declared latency must be the only one that fits
            if np.array_equal(seen[reset_end + other:reset_end + other + n], want):
                raise ValueError(f'{name}: the inputs are too uniform to prove the latency')

    sums = expected.sum(1)
    if sums.min() < -2 ** (circuit.sum_bits - 1) or sums.max() >= 2 ** (circuit.sum_bits - 1):
        raise ValueError('The declared sum width is too small')
    compare('member codes', got['codes'], expected, circuit.depth)
    compare('class sums', got['sums'], sums, latency)
    if circuit.winner:
        compare('winning class', got['winner'], sums.argmax(1), latency + 1)
    if circuit.summed and got['sums'][reset_end].any():
        raise ValueError('Reset does not clear the sums')
    if not np.array_equal(got['codes'][reset_end:reset_end + circuit.depth], circuit.codes_after_reset()):
        raise ValueError('Reset does not clear every pipeline register')
    lo = entries = 0
    for name, layer, row in table_modules(circuit):
        size, w = 2 ** layer.address_bits, layer.out_bits
        seen = (got['tables'][:size, lo:lo + w].astype(np.int64) << np.arange(w)).sum(1)
        if not np.array_equal(seen, layer.tables[row]):
            raise ValueError(f'{name}: table differs')
        lo, entries = lo + w, entries + size
    return dict(inputs=n, member_codes=int(expected.size), class_sums=int(sums.size), latency_cycles=latency,
                inputs_per_cycle=1, table_entries=entries, tables=len(table_modules(circuit)),
                sum_bits=circuit.sum_bits, largest_sum=int(sums.max()), smallest_sum=int(sums.min()),
                distinct_codes=int(len(np.unique(expected))), winner=circuit.winner)


def corner_and_random_codes(circuit, n=4096, seed=0):
    """All-lowest, all-highest and zero inputs, one extreme feature at a time, then uniform random codes."""
    lo, hi = -2 ** (circuit.in_bits - 1), 2 ** (circuit.in_bits - 1) - 1
    f = circuit.features
    corners = [np.full((1, f), v) for v in (lo, hi, 0, -1)]
    corners += [np.where(np.eye(f, dtype=bool), v, 0) for v in (lo, hi)]
    return np.concatenate([*corners, np.random.default_rng(seed).integers(lo, hi + 1, (n, f))])
