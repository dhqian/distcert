"""Depth-first proof search for one level, specialised to codes in which every qubit lies in exactly five checks.

Tree.level writes the certificate records of a level in chunks. The root is split by symmetry orbits (SPLIT_SYM),
inner nodes branch on an odd check (SPLIT_CHECK) or on a chain of qubits chosen by needle (SPLIT_QUBIT), and nodes are
closed by packing or fractional packing (CLOSE_PACK, CLOSE_LP) or by a lightening stabilizer (CLOSE_STAB). A node
without odd checks whose path is a nontrivial logical ends the level with ABORT, and the path is kept as a witness.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .binary import low, pop
from .witness_algebra import sparse, factor
from .deg5_choices import needle, edge_table, retain
from .deg3_deg6_search import trivial
from .trees import varint


@njit(cache=True, no_cfunc_wrapper=True)
def tables(checks, columns, order, stab, dual):
    size = len(order)
    width = checks.shape[1] - 1
    masks = np.zeros((size, columns.shape[1]), np.int32)
    touched = np.zeros((size, len(checks)), np.uint16)
    sorted_rows = np.zeros((len(checks), width), np.uint16)
    free = np.zeros(len(checks), np.int32)
    leader = np.full(len(stab), -1, np.int32)
    bias = np.zeros((size, dual.shape[1]), np.int32)
    for col in order:
        for pos in range(1, dual[col, 0] + 1):
            row = dual[col, pos]
            if leader[row] < 0:
                leader[row] = col
                bias[col, pos] = 1
            else:
                bias[col, pos] = 2
        for pos in range(1, columns[col, 0] + 1):
            row = columns[col, pos]
            mask = free[row] + 1
            masks[col, pos] = mask
            touched[col, row] = 1 << (pos - 1)
            sorted_rows[row, pop(free[row])] = col
            free[row] |= mask
    joint = np.zeros((len(checks), len(checks)), np.uint32)
    for col in range(size):
        for pos in range(1, columns[col, 0] + 1):
            row = columns[col, pos]
            for slot in range(1, pos):
                dest = columns[col, slot]
                joint[row, dest] |= masks[col, pos]
                joint[dest, row] |= masks[col, slot]
    return sorted_rows, masks, touched, joint, free, bias


@njit(cache=True, no_cfunc_wrapper=True)
def paths(columns, joint):
    width = len(joint)
    overlap = np.zeros((len(columns), width), np.uint8)
    lanes = np.zeros((len(columns), width), np.uint32)
    for col in range(len(columns)):
        for pos in range(1, columns[col, 0] + 1):
            src = columns[col, pos]
            for row in range(width):
                overlap[col, row] += pop(joint[src, row])
                if joint[src, row]:
                    lanes[col, row] |= 1 << (6 * (pos - 1))
    return overlap, lanes


@njit(inline="always")
def write(buffer, offset, value):
    buffer[offset] = value if value < 128 else (value & 127) | 128
    buffer[offset + 1] = value >> 7
    return offset + 1 + (value >= 128)


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def finish_pack(buffer, offset, odd, whole, halves):
    if halves:
        buffer[offset] = 33
        buffer[offset + 1] = 2
        buffer[offset + 2] = pop(whole | halves)
        offset += 3
        while whole:
            offset = write(buffer, offset, odd[low(whole)])
            buffer[offset] = 2
            offset += 1
            whole &= whole - 1
        while halves:
            offset = write(buffer, offset, odd[low(halves)])
            buffer[offset] = 1
            offset += 1
            halves &= halves - 1
    else:
        buffer[offset] = 32
        buffer[offset + 1] = pop(whole)
        offset += 2
        while whole:
            offset = write(buffer, offset, odd[low(whole)])
            whole &= whole - 1
    return offset


@njit(inline="always")
def toggle(col, columns, masks, free):
    for pos in range(1, columns[col, 0] + 1):
        free[columns[col, pos]] ^= masks[col, pos]


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def walk(limit, settings, buffer, data, work, pricing):
    columns, dual, sorted_rows, masks, touched, joint, bias, basis, reverse, order, bounds = data
    state, path, odd, counts, free, gap, graphs, aux, chain, frame, scratch, stats = work
    depth, root, offset = state[0], state[1], 0
    while offset < len(buffer) - 512:
        if depth == 0:
            if root >= len(bounds) - 1:
                buffer[offset] = 2
                return offset + 1, -1
            col = order[bounds[root]]
        else:
            pos = frame[depth, 0]
            if pos == frame[depth, 1]:
                if frame[depth, 2]:
                    offset = finish_pack(buffer, offset, odd[depth], frame[depth, 3], frame[depth, 4])
                for idx in range(pos):
                    toggle(chain[depth, idx], columns, masks, free)
                depth -= 1
                col = path[depth + 1]
                for slot in range(1, dual[col, 0] + 1):
                    gap[dual[col, slot]] += bias[col, slot]
                if depth == 0:
                    for idx in range(bounds[root] + 1, bounds[root + 1]):
                        toggle(order[idx], columns, masks, free)
                    root += 1
                continue
            col = chain[depth, pos]
            if frame[depth, 2]:
                buffer[offset] = 18
                offset = write(buffer, offset + 1, col)
            frame[depth, 0] += 1
        toggle(col, columns, masks, free)
        active = (1 << columns[col, 0]) - 1
        path[depth + 1] = col
        total = 0
        kept = 0
        for pos in range(counts[depth]):
            row = odd[depth, pos]
            mark = touched[col, row]
            active ^= mark
            kept |= np.int64(mark == 0) << (pos & 63)
            odd[depth + 1, total] = row
            total += mark == 0
        prefix = retain(graphs[depth + 1], graphs[depth], kept, counts[depth])
        while active:
            odd[depth + 1, total] = columns[col, low(active) + 1]
            total += 1
            active &= active - 1
        depth += 1
        counts[depth] = total
        spent = -1
        for slot in range(1, dual[col, 0] + 1):
            row = dual[col, slot]
            gap[row] -= bias[col, slot]
            if gap[row] <= 0:
                spent = row
        frame[depth, 0] = 0
        frame[depth, 1] = 0
        frame[depth, 2] = 0
        if total == 0:
            if not trivial(path, depth, basis, reverse, scratch):
                buffer[offset] = 3
                return offset + 1, depth
            continue
        if depth == limit:
            continue
        if spent >= 0:
            buffer[offset] = 36
            buffer[offset + 1] = 1
            offset = write(buffer, offset + 2, spent)
            stats[depth, 0] += 1
            continue
        if total <= 61:
            used, subset, halves = needle(
                odd[depth],
                total,
                limit - depth,
                free,
                sorted_rows,
                joint,
                graphs[depth],
                chain[depth],
                aux,
                settings,
                depth,
                pricing,
                prefix,
            )
        else:
            used, subset, halves = -1, odd[depth, 0], 0
            for idx in range(1, total):
                row = odd[depth, idx]
                if pop(free[row]) < pop(free[subset]):
                    subset = row
        if used < 0:
            buffer[offset] = 16
            offset = write(buffer, offset + 1, subset)
            bits = free[subset]
            length = 0
            while bits:
                chain[depth, length] = sorted_rows[subset, low(bits)]
                bits &= bits - 1
                length += 1
            frame[depth, 1] = length
            stats[depth, 1] += 1
            stats[depth, 2] += length
        elif not used:
            offset = finish_pack(buffer, offset, odd[depth], subset, halves)
            stats[depth, 3 + (halves != 0)] += 1
        else:
            frame[depth, 1] = used
            frame[depth, 2] = 1
            frame[depth, 3] = subset
            frame[depth, 4] = halves
            stats[depth, 5] += 1
            stats[depth, 6] += used
    state[0], state[1] = depth, root
    return offset, 0


class Tree:
    def __init__(self, adj, span, parts, split):
        (checks, columns), (stab, dual) = adj
        size = len(columns)
        order = np.concatenate(parts).astype(np.int32)
        bounds = np.cumsum([0] + list(map(len, parts)))
        sorted_rows, masks, touched, joint, free, bias = tables(checks, columns, order, stab, dual)
        self.data = columns, dual, sorted_rows, masks, touched, joint, bias, span[0], span[2], order, bounds
        self.free = free
        self.gap = stab[:, 0].copy()
        self.split = split
        # empirical settings of deg5_choices: cost exponents and depth limits
        self.settings = np.array([120, 60, 8, 2, 7], np.int64)
        overlap, lanes = paths(columns, joint)
        tags = edge_table(columns, checks, lanes)
        # empirical bonus of the branch cost in deg5_choices, indexed by a number of qubits
        rates = np.array([0, 32, 53, 64, 70, 74] + [76 + idx * 2 for idx in range(64)], np.int64)
        self.pricing = (
            touched,
            overlap,
            tags,
            np.zeros(size),
            np.empty(size, np.int32),
            np.zeros(size, np.int64),
            np.empty(64),
            np.empty(size),
            lanes,
            rates,
            np.empty(64, np.int64),
        )
        self.buffer = np.empty(131072, np.uint8)

    def level(self, limit):
        size = len(self.data[0])
        depth = limit + 1
        path = np.empty(depth, np.int32)
        self.stats = np.zeros((depth, 7), np.int64)
        work = (
            np.zeros(2, np.int64),
            path,
            np.empty((depth, depth * 5), np.uint16),
            np.zeros(depth, np.int32),
            self.free.copy(),
            self.gap.copy(),
            np.empty((depth, 64), np.int64),
            np.empty(size, np.uint16),
            np.empty((depth, size), np.uint16),
            np.zeros((depth, 5), np.int64),
            np.empty((size + 63) // 64, np.uint64),
            self.stats,
        )
        prefix = b"\x01" + varint(limit) + self.split
        self.witness = None
        self.done = False
        while True:
            length, status = walk(limit, self.settings, self.buffer, self.data, work, self.pricing)
            if status > 0:
                self.witness = path[1 : status + 1].copy()
            self.done = status != 0
            yield prefix + self.buffer[:length].tobytes()
            if status:
                return
            prefix = b""


def make(proof):
    run = proof.run
    checks, columns = run.adj[0]
    if (
        not proof.single_intersection
        or columns.shape[1] != 6
        or not np.all(columns[:, 0] == 5)
        or max(len(checks), run.size, len(run.adj[1][0])) >= 1 << 14
        or 8 * len(checks) ** 2 + 8 * checks.size + 8 * len(checks) * run.size > 128 << 20
    ):
        return None
    roots, orbit = proof.problem[0][2:4]
    parts = [np.flatnonzero(orbit == idx) for idx in range(len(roots))]
    tree = Tree(run.adj, proof.problem[4], parts, proof.split)
    if len(parts) == 2 and run.upper > 16:
        reverse = Tree(run.adj, proof.problem[4], parts[::-1], proof.split)
        for trial in (tree, reverse):
            next(trial.level(12))
        if reverse.done and (not tree.done or reverse.stats[:, 6].sum() < tree.stats[:, 6].sum()):
            tree = reverse
    tree.header = proof.header(tree.data[-2], len(checks), proof.syms, [])
    return tree


def warmup():
    checks = np.repeat(np.eye(4, dtype=np.uint8), 5, axis=0)
    adj = sparse(checks), sparse(checks)
    order = np.arange(4, dtype=np.int32)
    base, marks, _, _, reverse = factor(adj[1][0], order, np.zeros(4, np.uint64))
    tree = Tree(adj, (base, marks, reverse), [order], b"\x13\x00")
    list(tree.level(4))
