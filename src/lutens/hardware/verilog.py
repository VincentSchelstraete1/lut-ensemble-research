"""Write a Circuit as Verilog, with a test bench for simulation.

The table and register style follows logicnets/verilog.py (Copyright (C) 2021 Xilinx, Inc, Apache-2.0),
so synthesis sees the same constructs as in the original projects. Module hierarchy:

  ensemble            input register, members, combiner, optional winner
    member_P          layers of tables with a register before each, P = position in the trained ensemble
      member_P_L_N    truth table of neuron N in layer L
    combiner          signed class sums
    winner            class with the highest sum, ties go to the lowest class as in argmax
"""


def _concat(parts):
    return '{' + ', '.join(parts) + '}'


def _register(name, width, value):
    return (f'  reg [{width - 1}:0] {name};\n'
            f'  always @(posedge clk) {name} <= rst ? {width}\'d0 : {value};\n')


def table_modules(circuit):
    """(name, layer, row) of every table, in the order of the test bench's output."""
    return [(f'member_{m.position}_{i}_{n}', l, r) for m in circuit.members
            for i, l in enumerate(m.layers) for r, n in enumerate(l.neurons)]


def _table(name, layer, row):
    a, w = layer.address_bits, layer.out_bits
    cases = '\n'.join(f"      {a}'d{i}: r = {w}'d{v};" for i, v in enumerate(layer.tables[row]))
    return (f'module {name} (input [{a - 1}:0] a, output [{w - 1}:0] y);\n'
            f'  (*rom_style = "distributed"*) reg [{w - 1}:0] r;\n'
            f'  assign y = r;\n  always @* begin\n    case (a)\n{cases}\n    endcase\n  end\nendmodule\n')


def _member(circuit, m):
    source, width = 'x', len(circuit.used) * circuit.in_bits
    body = []
    for i, l in enumerate(m.layers):
        body.append(f'  // {l.kind}: {len(l.neurons)} of {l.total} tables are reachable\n  wire [{l.width - 1}:0] s{i};\n')
        for r, n in enumerate(l.neurons):
            address = _concat(f'{source}[{(j + 1) * l.in_bits - 1}:{j * l.in_bits}]' for j in l.inputs[r])
            name = f'member_{m.position}_{i}_{n}'
            body.append(f'  {name} n{i}_{n} (.a({address}), .y(s{i}[{(r + 1) * l.out_bits - 1}:{r * l.out_bits}]));\n')
        if i < len(m.layers) - 1:
            body.append(_register(f'r{i}', l.width, f's{i}'))
            source = f'r{i}'
    source = f's{len(m.layers) - 1}'
    for d in range(circuit.delay(m)):   # wait for the deepest member
        body.append(_register(f'delay{d}', m.layers[-1].width, source))
        source = f'delay{d}'
    clock = '' if len(m.layers) + circuit.delay(m) == 1 else 'input clk, input rst, '
    return (f'module member_{m.position} ({clock}input [{width - 1}:0] x, output [{m.layers[-1].width - 1}:0] y);\n'
            + ''.join(body) + f'  assign y = {source};\nendmodule\n')


def _combiner(circuit):
    k, c, b, w = len(circuit.members), circuit.classes, circuit.code_bits, circuit.sum_bits
    body = []
    for j in range(c):
        terms = []
        for i in range(k):
            lo = (i * c + j) * b
            sign = f'{{{w - b}{{codes[{lo + b - 1}]}}}}, ' if w > b else ''
            body.append(f'  wire signed [{w - 1}:0] m{i}_c{j} = {{{sign}codes[{lo + b - 1}:{lo}]}};\n')
            terms.append(f'm{i}_c{j}')
        while len(terms) > 1:   # a balanced tree that also takes odd numbers of members
            terms = [f'({p} + {q})' for p, q in zip(terms[::2], terms[1::2])] + (terms[-1:] if len(terms) % 2 else [])
        body.append(f'  wire signed [{w - 1}:0] sum{j} = {terms[0]};\n')
    total = _concat(f'sum{j}' for j in reversed(range(c)))
    return (f'module combiner (input clk, input rst, input [{k * c * b - 1}:0] codes, output [{c * w - 1}:0] sums);\n'
            + ''.join(body) + _register('r', c * w, total) + '  assign sums = r;\nendmodule\n')


def _winner(circuit):
    c, w = circuit.classes, circuit.sum_bits
    n = (c - 1).bit_length()
    body = [f'  wire signed [{w - 1}:0] s{j} = sums[{(j + 1) * w - 1}:{j * w}];\n' for j in range(c)]
    body.append(f"  wire signed [{w - 1}:0] best0 = s0;\n  wire [{n - 1}:0] who0 = {n}'d0;\n")
    for j in range(1, c):
        body.append(f'  wire signed [{w - 1}:0] best{j} = s{j} > best{j - 1} ? s{j} : best{j - 1};\n'
                    f"  wire [{n - 1}:0] who{j} = s{j} > best{j - 1} ? {n}'d{j} : who{j - 1};\n")
    # The last maximum itself is not needed.
    body[-1] = body[-1].split('\n', 1)[1]
    return (f'module winner (input clk, input rst, input [{c * w - 1}:0] sums, output [{n - 1}:0] y);\n'
            + ''.join(body) + _register('r', n, f'who{c - 1}') + '  assign y = r;\nendmodule\n')


def verilog(circuit):
    k, c, b, w = len(circuit.members), circuit.classes, circuit.code_bits, circuit.sum_bits
    q, width = circuit.in_bits, len(circuit.used) * circuit.in_bits
    parts = [_table(*t) for t in table_modules(circuit)]
    parts += [_member(circuit, m) for m in circuit.members]
    ports = [f'input clk, input rst, input [{circuit.features * q - 1}:0] x', f'output [{c * w - 1}:0] sums']
    picked = _concat(f'x[{(j + 1) * q - 1}:{j * q}]' for j in reversed(circuit.used))
    body = [f'  // features read by some member: {", ".join(map(str, circuit.used))}\n',
            _register('x_r', width, picked), f'  wire [{k * c * b - 1}:0] codes;\n']
    for i, m in enumerate(circuit.members):
        clock = '' if circuit.depth == 1 else '.clk(clk), .rst(rst), '
        body.append(f'  member_{m.position} m{m.position} ({clock}.x(x_r), .y(codes[{(i + 1) * c * b - 1}:{i * c * b}]));\n')
    if circuit.summed:
        parts.append(_combiner(circuit))
        body.append('  combiner add (.clk(clk), .rst(rst), .codes(codes), .sums(sums));\n')
    else:
        body.append('  assign sums = codes;\n')
    if circuit.winner:
        parts.append(_winner(circuit))
        ports.append(f'output [{(c - 1).bit_length() - 1}:0] winner')
        body.append('  winner choose (.clk(clk), .rst(rst), .sums(sums), .y(winner));\n')
    head = (f'// Written by lutens export. Input x: {circuit.features} features of {q} bits. Output sums: {c} classes of {w} bits.\n'
            f'// Both are two\'s complement, item 0 lowest. Latency {circuit.latency} clock edges, one input per clock.\n')
    return head + '\n'.join([*parts, f'module ensemble ({", ".join(ports)});\n' + ''.join(body) + 'endmodule\n'])


def test_bench(circuit):
    """Simulation only: also shows the member codes and every table on a common address."""
    c, w, codes = circuit.classes, circuit.sum_bits, len(circuit.members) * circuit.classes * circuit.code_bits
    tables = table_modules(circuit)
    address, width = max(l.address_bits for _, l, _ in tables), sum(l.out_bits for _, l, _ in tables)
    win = (c - 1).bit_length()
    body, lo = [], 0
    for name, l, _ in tables:
        body.append(f'  {name} t_{name} (.a(address[{l.address_bits - 1}:0]), .y(tables[{lo + l.out_bits - 1}:{lo}]));\n')
        lo += l.out_bits
    return (f'module bench (input clk, input rst, input [{circuit.features * circuit.in_bits - 1}:0] x, '
            f'input [{address - 1}:0] address, output [{c * w - 1}:0] sums, output [{win - 1}:0] winner, '
            f'output [{codes - 1}:0] codes, output [{width - 1}:0] tables);\n'
            f'  ensemble dut (.clk(clk), .rst(rst), .x(x), .sums(sums){", .winner(winner)" if circuit.winner else ""});\n'
            + ('' if circuit.winner else f"  assign winner = {win}'d0;\n")
            + '  assign codes = dut.codes;\n' + ''.join(body) + 'endmodule\n')
