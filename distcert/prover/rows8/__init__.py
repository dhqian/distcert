"""Packing prover for codes whose check rows have weight 8, each with five qubits of column weight 3 and three of
column weight 5, and whose stabilizer rows have weight 8; runner.solve tries it early on such codes. The header
declares the Tanner-graph automorphisms that preserve the stabilizers and, as extra checks, pairs of rows that share
one qubit and ring checks. Engine.level() proves a level with the tree search of rows8.tree and copies the subtree
of a root orbit, with qubits and checks relabelled, to later orbits of the same local structure."""

import numpy as np
from .layout import incidence, automorphisms, peel, align, pairs, header, local_paths, preserves
from .tree import walk, refresh
from .rings import make_rings
from .copies import correspond, remaps, translate
from .bitsets import masks, prepare


def varint(value):
    value = int(value)
    result = bytearray()
    while value >= 128:
        result.append((value & 127) | 128)
        value >>= 7
    result.append(value)
    return bytes(result)


def reduce_bits(base, bits):
    while bits:
        leading = bits.bit_length()
        if leading not in base:
            break
        bits ^= base[leading]
    return bits


def echelon(matrix):
    base = {}
    for data in np.packbits(matrix, axis=1, bitorder="little"):
        bits = reduce_bits(base, int.from_bytes(data, "little"))
        if bits:
            base[bits.bit_length()] = bits
    return base


class Engine:
    def __init__(self, check, stab, stab_mat, warm=False):
        self.copies = {}
        rows, cols = incidence(check)
        stabilizers, gcols = incidence(stab)
        perms = automorphisms(rows, cols, stabilizers, gcols)
        if not warm and not len(perms):
            return
        near, spread = local_paths(rows, cols)
        self.order, self.limits = peel(rows, cols, perms, spread)
        twins = correspond(rows, cols, stabilizers, gcols, self.order, self.limits)
        if not warm and not twins:
            return
        top = align(rows, cols, stabilizers, gcols, self.order)
        labels, extra = pairs(rows, cols)
        prices = np.where(cols[:, 0] == cols[:, 0].min(), 100, 5).astype(np.int32)
        terms = make_rings(rows, cols, labels, extra)
        self.copies = remaps(twins, labels, len(rows) + len(extra), terms, len(cols))
        self.graph = rows, cols, stabilizers, gcols, top, labels, prices, near, terms, len(rows) + len(extra)
        self.perms = perms
        self.header = header(len(rows), self.order, perms, extra, terms)
        self.split = b"\x13" + varint(len(perms)) + b"".join(map(varint, range(len(perms))))
        self.stab = stab_mat
        self.base = None
        self.out = np.empty(1 << 21, np.uint8)
        self.frames = np.empty((len(cols) + 2, 2), np.int32)
        self.stack = np.empty((len(cols) + 2, max(2, rows.shape[1])), np.int32)
        self.state = (
            np.zeros(len(cols), np.int32),
            np.empty(len(rows), np.int32),
            np.full(len(rows), -1, np.int32),
            np.zeros(len(stabilizers), np.int32),
            np.zeros(len(rows), np.int32),
            np.empty(len(rows) + len(terms), np.int32),
            np.empty(rows.shape[1], np.int32),
            np.empty((len(rows), 2), np.int32),
        )
        self.bits = masks(rows, terms, self.order)

    def level(self, limit, proof, trace=None):
        stats = np.zeros(32, np.int64)
        fixed, odd, slots, hits, costs, pack, alts, rejects = self.state
        fixed.fill(0)
        refresh(self.graph, self.state)
        cols = self.graph[1]
        proof(b"\x01" + varint(limit) + self.split)
        pos = 0
        saved = {}
        available = 24 << 20
        masters = {source for source, _, _ in self.copies.values()}
        for index, start in enumerate(self.limits[:-1]):
            root = self.order[start]
            high = bool(cols[root, 0] > 3)
            prepare(fixed, self.bits[0], self.bits[1], self.bits[4])
            cache = bytearray() if index in masters else None
            initial = stats.copy()
            begin = pos
            self.frames[0] = 0, 1
            self.stack[0, 0] = root
            depth = total = weight = 0
            if index in self.copies and self.copies[index][0] in saved:
                source, col_map, row_map = self.copies[index]
                data, diff = saved[source]
                direct = 4 * len(data) <= len(self.out) - pos
                translated = self.out[pos:] if direct else np.empty(4 * len(data), np.uint8)
                used = translate(data, translated, col_map, row_map)
                if used >= 0:
                    if direct:
                        pos += used
                    elif used <= len(self.out) - pos:
                        self.out[pos : pos + used] = translated[:used]
                        pos += used
                    else:
                        if pos:
                            proof(self.out[:pos].tobytes())
                            pos = 0
                        proof(translated[:used].tobytes())
                    stats += diff
                    depth = -1
            while depth >= 0:
                pos, depth, total, weight, zero = walk(
                    self.graph,
                    self.state,
                    self.bits,
                    self.frames,
                    self.stack,
                    self.out,
                    stats,
                    high,
                    limit,
                    pos,
                    depth,
                    total,
                    weight,
                )
                if zero:
                    if self.base is None:
                        self.base = echelon(self.stab)
                    bits = int.from_bytes(np.packbits(fixed == 1, bitorder="little"), "little")
                    if reduce_bits(self.base, bits):
                        proof(self.out[:pos].tobytes() + b"\x03")
                        return -weight
                if pos >= len(self.out) - 65536:
                    packet = self.out[:pos].tobytes()
                    proof(packet)
                    if cache is not None:
                        cache.extend(packet[begin:])
                        if len(cache) > available:
                            cache = None
                    pos = 0
                    begin = 0
            if (
                cache is not None
                and len(cache) + pos - begin <= available
                and stats[4] == initial[4]
                and stats[5] == initial[5]
            ):
                cache.extend(self.out[begin:pos].tobytes())
                available -= len(cache)
                saved[index] = np.frombuffer(cache, np.uint8), stats - initial
            if trace is not None:
                proof(self.out[:pos].tobytes())
                trace(index, self.graph[1][root, 0], stats.copy())
                pos = 0
            fixed[self.order[start : self.limits[index + 1]]] = -1
            if index + 2 < len(self.limits):
                refresh(self.graph, self.state)
        proof(self.out[:pos].tobytes() + b"\x02")
        return int(stats[0])


def warmup(ctx):
    from ..front.sparse.conversion import sparse_matrix

    check, stab = ctx.toy_codes()["toric3"]
    order = np.arange(check.shape[1])
    engine = Engine(sparse_matrix(check, order), sparse_matrix(stab, order), stab, warm=True)
    engine.level(2, lambda data: None)
    preserves(engine.graph[2], engine.graph[3], engine.perms)
    translate(np.empty(0, np.uint8), engine.out, engine.order, engine.order)


def run(ctx, check, stab, stab_mat, degree):
    if not (
        len(check[4]) <= 2304
        and np.all(check[4] == 8)
        and np.all(stab[4] == 8)
        and len(stab[4])
        and np.diff(stab[2]).max() <= 8
        and np.all((degree == 3) | (degree == 5))
        and np.all((degree[check[1]].reshape(-1, 8) == 3).sum(axis=1) == 5)
    ):
        return False
    engine = Engine(check, stab, stab_mat)
    if not engine.copies:
        return False
    ctx.proof(engine.header)
    target = int(ctx.upper_bound) - 2
    limit = min(16 if ctx.elapsed() < 0.056 else 14, target)
    while limit <= target:
        count = engine.level(limit, ctx.proof)
        if count < 0 or limit == target:
            return True
        if limit == 16 and count * 0.000025 + ctx.elapsed() < 0.96:
            limit = min(20, target)
        elif limit == 14:
            limit = min(18, target)
        else:
            limit += 2
    return True
