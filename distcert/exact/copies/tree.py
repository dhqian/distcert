"""The depth-first proof search of the copies package.

Engine writes the certificate of one sector. The root of each level is a SPLIT_SYM over the declared symmetries;
below it the search branches on odd checks (SPLIT_CHECK) or on single qubits (SPLIT_QUBIT) and closes nodes by
CLOSE_STAB with one stabilizer or by the packings of the packing module. walk runs the search for a bounded number
of nodes, so that Engine.level can yield between chunks of records.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from ..witness_algebra import sparse
from .css import head, orbits, var, counted, mask, reduce_row
from .packing import analyze, put, quickpack


@register_jitable(cache=True, no_cfunc_wrapper=True)
def toggle(column, length, odd, locations, size):
    for offset in range(length):
        row = column[offset]
        which = locations[row]
        if which < 0:
            locations[row] = size
            odd[size] = row
            size += 1
        else:
            size -= 1
            last = odd[size]
            locations[last] = which
            odd[which] = last
            locations[row] = -1
    return size


@register_jitable(cache=True, no_cfunc_wrapper=True)
def stabilize(bit, stabs, nstabs, lengths, top, hits, inside, buffer, pos):
    for offset in range(nstabs[bit]):
        row = stabs[bit, offset]
        twice = 2 * hits[row]
        if twice > lengths[row] or (twice == lengths[row] and not inside[top[row]]):
            buffer[pos] = 0x24
            buffer[pos + 1] = 1
            return put(buffer, pos + 2, row)
    return -1


@njit(cache=True, no_cfunc_wrapper=True)
def walk(data, stacks, work, trail, limit, buffer, maxnodes, rounds, greedy, histogram):
    rows, lengths, cols, degrees, stabs, nstabs, spans, top, costs, orbit, offsets = data
    branches, indices, counts, blocked, inside, odd, locations, hits, marks, binary, excluded, nexcl = stacks
    depth, size, stamp, entering = trail[0], trail[1], trail[2], trail[3]
    start = stamp
    pos = 0
    status = 0
    maxpos = len(buffer) - 12 * len(rows) - 64
    while pos < maxpos and stamp - start < maxnodes:
        if entering:
            fresh = entering == 1
            entering = 0
            stamp += 1
            bit = branches[depth - 1, indices[depth - 1] - 1]
            budget = limit - depth
            histogram[depth] += 1
            if size == 0:
                status = 2
                break
            if budget > 0:
                result = -1
                if fresh and nstabs[bit]:
                    result = stabilize(bit, stabs, nstabs, spans, top, hits, inside, buffer, pos)
                if result < 0 and greedy and size > budget:
                    result = quickpack(rows, lengths, odd, size, budget, blocked, marks, stamp, work[5], buffer, pos)
                if result < 0:
                    result, chosen = analyze(
                        rows, lengths, costs, odd, size, budget, blocked, work, buffer, pos, rounds
                    )
                if result >= 0:
                    pos = result
                elif work[9][3] >= 0:
                    qubit = work[9][3]
                    buffer[pos] = 0x12
                    pos = put(buffer, pos + 1, qubit)
                    binary[depth] = 1
                    counts[depth] = 1
                    branches[depth, 0] = qubit
                else:
                    buffer[pos] = 0x10
                    pos = put(buffer, pos + 1, chosen)
                    total = 0
                    for offset in range(lengths[chosen]):
                        qubit = rows[chosen, offset]
                        if not blocked[qubit]:
                            branches[depth, total] = qubit
                            total += 1
                    counts[depth] = total
        index = indices[depth]
        if index < counts[depth]:
            bit = branches[depth, index]
            indices[depth] = index + 1
            blocked[bit] = 1
            inside[bit] = 1
            for offset in range(nstabs[bit]):
                hits[stabs[bit, offset]] += 1
            size = toggle(cols[bit], degrees[bit], odd, locations, size)
            depth += 1
            counts[depth] = 0
            indices[depth] = 0
            entering = 1
        elif binary[depth]:
            # Second child of SPLIT_QUBIT: the qubit moves to Out, and the depth and the syndrome stay the same.
            excluded[depth, nexcl[depth]] = branches[depth, 0]
            nexcl[depth] += 1
            binary[depth] = 0
            indices[depth] = 0
            counts[depth] = 0
            entering = 2
        else:
            if depth == 0:
                status = 1
                break
            for offset in range(index):
                blocked[branches[depth, offset]] = 0
            for offset in range(nexcl[depth]):
                blocked[excluded[depth, offset]] = 0
            nexcl[depth] = 0
            depth -= 1
            previous = indices[depth] - 1
            bit = branches[depth, previous]
            inside[bit] = 0
            for offset in range(nstabs[bit]):
                hits[stabs[bit, offset]] -= 1
            if depth == 0:
                for offset in range(offsets[previous], offsets[previous + 1]):
                    blocked[orbit[offset]] = 1
            size = toggle(cols[bit], degrees[bit], odd, locations, size)
    trail[0], trail[1], trail[2], trail[3] = depth, size, stamp, entering
    return pos, status


def zeros(*shape):
    return np.zeros(shape, dtype=np.int32)


def adjacency(table, ranks=None):
    counts = table[:, 0].copy()
    if table.shape[1] == 1:
        return zeros(len(table), 1), counts
    neighbors = table[:, 1:].copy()
    if ranks is not None:
        keys = ranks[neighbors]
        keys[np.arange(neighbors.shape[1]) >= counts[:, None]] = len(ranks)
        neighbors = np.take_along_axis(neighbors, keys.argsort(axis=1), axis=1)
    return neighbors, counts


@njit(cache=True, no_cfunc_wrapper=True)
def front_order(rows, lengths, cols, degrees):
    pressure = np.ones(len(rows), np.float64)
    scores = np.zeros(len(cols), np.float64)
    order = np.empty(len(cols), np.int32)
    for step in range(len(order)):
        bit = np.argmax(scores)
        order[step] = bit
        scores[bit] = -np.inf
        for offset in range(degrees[bit]):
            row = cols[bit, offset]
            pressure[row] *= 1.8
            for index in range(lengths[row]):
                scores[rows[row, index]] += pressure[row]
    return order


class Engine:
    def __init__(self, checks, stabs, syms, sector, pivots, order=None, slope=0.62, rounds=5, adj=None, probe=False):
        nchecks, nbits = checks.shape
        if adj is None:
            adj = sparse(checks), sparse(stabs)
        cols, degrees = adjacency(adj[0][1])
        if order is None:
            if not syms and degrees.min() * 1.25 >= degrees.max() and adj[0][0][:, 0].max(initial=0) < 100:
                order = front_order(*adjacency(adj[0][0]), cols, degrees).tolist()
            else:
                order = np.argsort(-degrees, kind="stable").tolist()
        ranks = np.argsort(order)
        rows, lengths = adjacency(adj[0][0], ranks)
        stabcols, nstabs = adjacency(adj[1][1])
        stabrows, spans = adjacency(adj[1][0], ranks)
        top = stabrows[:, 0].copy()
        maxdeg = cols.shape[1]
        costs = 0.05 + np.exp(
            np.clip(slope * (2 * np.arange(maxdeg + 1) - degrees[:, None] + np.median(degrees) - 2), -15, 20)
        )
        orblist = orbits(order, syms)
        orbit = np.array([bit for group in orblist for bit in group], dtype=np.int32)
        offsets = np.cumsum([0] + list(map(len, orblist)), dtype=np.int32)
        self.roots = orbit[offsets[:-1]]
        self.data = rows, lengths, cols, degrees, stabcols, nstabs, spans, top, costs, orbit, offsets
        self.work = (
            zeros(nbits),
            zeros(nbits, maxdeg),
            zeros(nbits),
            zeros(nchecks),
            zeros(nbits),
            zeros(nchecks),
            zeros(int(degrees.sum())),
            zeros(nbits),
            np.zeros(64, np.uint64),
            zeros(4),
        )
        if np.mean(lengths) >= 10:
            self.work[-1][:3] = (100, 0, 2)
        self.buffer = np.empty(262144 + nchecks * 12, dtype=np.uint8)
        self.header = b"" if probe else head(nbits, nchecks, order, syms)
        self.root = b"\x13" + counted(range(len(syms)))
        self.rounds = rounds
        self.greedy = np.mean(lengths) < 16
        self.sector = sector
        self.pivots = pivots
        self.first = True

    def level(self, limit, send, submit, maxnodes=8000, stop=None, fragment=False):
        rows, _, cols, _, _, _, spans = self.data[:7]
        nbits, nchecks = len(cols), len(rows)
        branches = zeros(limit + 1, nbits)
        indices, counts = zeros(limit + 1), zeros(limit + 1)
        counts[0] = len(self.roots) if stop is None else stop
        branches[0, : counts[0]] = self.roots[: counts[0]]
        stacks = (
            branches,
            indices,
            counts,
            zeros(nbits),
            zeros(nbits),
            zeros(nchecks),
            np.full(nchecks, -1, np.int32),
            zeros(len(spans)),
            np.zeros(nbits, np.int64),
            zeros(limit + 1),
            zeros(limit + 1, nbits),
            zeros(limit + 1),
        )
        trail = np.zeros(4, np.int64)
        self.histogram = np.zeros(limit + 1, np.int64)
        prefix = (self.header if self.first else b"") + b"\1" + var(limit) + self.root
        if fragment:
            prefix = b""
        self.first = False
        while True:
            length, status = walk(
                self.data,
                stacks,
                self.work,
                trail,
                limit,
                self.buffer,
                maxnodes,
                self.rounds,
                self.greedy,
                self.histogram,
            )
            payload = prefix + self.buffer[:length].tobytes()
            prefix = b""
            if status == 1:
                send(self.sector, payload if fragment or stop is not None else payload + b"\2")
                return True
            if status == 2:
                support = np.flatnonzero(stacks[4]).tolist()
                if fragment or reduce_row(mask(support), self.pivots):
                    submit(self.sector, support)
                    send(self.sector, payload if fragment else payload + b"\3")
                    return False
            if payload:
                send(self.sector, payload)
            yield trail[2]
