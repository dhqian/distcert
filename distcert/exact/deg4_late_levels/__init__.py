"""Proof search for sector X at levels 16 to 28 of codes in which every qubit lies in four checks.

make accepts codes with an X-Z duality whose checks all have the same weight, at most 16, no two checks sharing more
than one qubit, and two to 24 qubit orbits of at least two qubits each; the general search can switch to it for its
later levels. Tree orders the orbits by short trial searches (reorder), declares sums of two checks that share a qubit
as extra checks (forest.bank), and proves a level orbit by orbit with forest.blocks.
"""

import struct
import numpy as np
from ..structure import label_matrix
from .forest import bank, blocks, configuration, exclude, prepare


def vint(number):
    number = int(number)
    buf = bytearray()
    while number >= 128:
        buf.append(number % 128 + 128)
        number >>= 7
    buf.append(number)
    return buf


def series(items):
    return b"".join(map(vint, items))


def header(checks, order, group, extra=()):
    count, size = checks.shape
    body = series([size, count, 1]) + series(order) + vint(len(extra))
    body += b"".join(vint(len(row)) + series(row) for row in extra)
    body += vint(len(group)) + b"".join(map(series, group)) + bytes(6)
    return b"FDLB\x05" + struct.pack("<I", len(body)) + body


def start(level, group):
    return series([1, level, 19, len(group)]) + series(range(len(group)))


def ordered(parts):
    return np.array([col for part in parts for col in part], np.int32)


MAX_LEVEL = 28


def warmup():
    checks = np.tile(np.eye(4, dtype=np.uint8), (4, 1))
    parts = [[0], [1, 2, 3]]
    data = prepare(checks, ordered(parts))
    list(blocks(data, parts, 4, configuration(), label_matrix(checks)))


def make(proof, target):
    run = proof.run
    checks, stabs = run.source
    rows, cols = run.adj[0]
    table_bytes = len(rows) * (11 * run.size + 10 * len(rows))
    if (
        run.expanded
        or run.dual is None
        or proof.side
        or proof.step != 2
        or not proof.single_intersection
        or not 16 <= target <= MAX_LEVEL
        or cols.shape[1] != 5
        or not np.all(cols[:, 0] == 4)
        or np.ptp(rows[:, 0])
        or rows.shape[1] > 17
        or 2 * table_bytes > 160 << 20
        or max(2 * len(rows), run.size) > 1 << 14
    ):
        return None
    roots, orbit = proof.problem[0][2:4]
    if not 2 <= len(roots) <= 24:
        return None
    parts = [np.flatnonzero(orbit == idx).astype(np.int32) for idx in range(len(roots))]
    if min(map(len, parts)) < 2:
        return None
    parts.sort(key=lambda part: (-len(part), part[0]))
    checks = np.ascontiguousarray(checks).copy()
    data = prepare(checks, ordered(parts))
    if data is None:
        return None
    return Tree(checks, stabs, parts, proof.syms, data)


def reorder(data, pending, params, labels):
    chosen = []
    tables, initial = data
    live = initial.copy()
    for _ in range(min(3, len(pending) - 1)):
        costs = [sum(map(len, blocks((tables, live), [part], 12, params, labels))) for part in pending]
        chosen.append(pending.pop(int(np.argmin(costs))))
        exclude(tables, live, chosen[-1])
    return chosen + pending


class Tree:
    def __init__(self, checks, stabs, parts, syms, data):
        self.labels = label_matrix(stabs)
        self.params = configuration()
        self.parts = reorder(data, parts, self.params, self.labels)
        self.syms = syms
        order = ordered(self.parts)
        self.data = prepare(checks, order)
        extra = bank(self.data, self.parts, self.params)
        self.header = header(checks, order, syms, extra)

    def level(self, target):
        self.done = False
        self.witness = None
        self.params[22] = 7 if target >= 18 else 3
        yield start(target, self.syms)
        self.witness = yield from blocks(self.data, self.parts, target, self.params, self.labels)
        self.done = True
        yield b"\x03" if self.witness else b"\x02"
