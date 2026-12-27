"""Depth-first proof search for one level, used by general when the levels grow large.

Tree orders the qubits by symmetry orbits (structure.roots) and yields the header and the records of each level in
chunks. The root splits by symmetry orbits (SPLIT_SYM). A node is closed by a lightening stabilizer (CLOSE_STAB) or by
a packing or fractional packing of odd checks (CLOSE_PACK, CLOSE_LP), possibly after a chain of qubit branches
(SPLIT_QUBIT); otherwise it branches on an odd check (SPLIT_CHECK). make sets the search parameters from the qubit
degrees and, when every qubit lies in four checks, picks the root order whose trial run of level 10 is cheapest.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .structure import roots, csr, positions, header, numbers, bit_index, paths, label_matrix, toggle
from .packing import pack, choose, encode, emit, reprice


@register_jitable(cache=True, no_cfunc_wrapper=True)
def logical(labels, selected, depth):
    for block in range(labels.shape[1]):
        parity = np.uint64(0)
        for idx in range(1, depth + 1):
            parity ^= labels[selected[idx], block]
        if parity:
            return True
    return False


@njit(cache=True, no_cfunc_wrapper=True)
def walk(target, level, layout, stab, masks, joint, labels, order, starts, state, buffer, aux, cfg, table, stats):
    rows, cols, degree, width = layout
    srows, scols, sdegree, swidth = stab
    free, score, flip, synd, sizes, chains, indices, lengths, selected, words, halves, root = state
    offset = 0
    work, costs = np.zeros((64, 2)), np.zeros(64)
    while level >= 0 and offset < len(buffer) - 16384:
        # The children of a frame are the root orbits (level 0), the free qubits of an odd check, or a chain of qubits.
        idx = indices[level]
        if idx == lengths[level]:
            if not level:
                buffer[offset] = 2
                return -1, offset + 1
            if words[level] | halves[level]:
                offset = emit(buffer, offset, synd[level], words[level], halves[level])
            for jj in range(idx):
                toggle(free, masks, cols, degree, chains[level, jj])
            old = selected[level]
            for jj in range(sdegree[old]):
                row = scols[old, jj]
                score[row] -= 2 - (srows[row, 0] == old)
            level -= 1
            continue
        indices[level] = idx + 1
        if not level:
            if idx:
                for pp in range(starts[idx - 1] + 1, starts[idx]):
                    toggle(free, masks, cols, degree, order[pp])
            col = order[starts[idx]]
        else:
            col = chains[level, idx]
            if words[level] | halves[level]:
                buffer[offset] = 18
                offset = encode(buffer, offset + 1, col)
        toggle(free, masks, cols, degree, col)
        depth = level + 1
        selected[depth] = col
        odd = synd[depth]
        for jj in range(degree[col]):
            flip[cols[col, jj]] = 1 << jj
        add = (1 << degree[col]) - 1
        count = 0
        for jj in range(sizes[level]):
            row = synd[level, jj]
            flag = flip[row]
            add ^= flag
            odd[count] = row
            count += flag == 0
        for jj in range(degree[col]):
            flip[cols[col, jj]] = 0
        while add:
            odd[count] = cols[col, bit_index(add)]
            count += 1
            add &= add - 1
        left = target - depth
        if not count:
            if logical(labels, selected, depth):
                buffer[offset] = 3
                return -1 - depth, offset + 1
            continue
        if left == 0:
            continue
        closed = -1
        for jj in range(sdegree[col]):
            row = scols[col, jj]
            if score[row] + 2 - (srows[row, 0] == col) >= swidth[row]:
                closed = row
                break
        if closed != -1:
            buffer[offset] = 36
            buffer[offset + 1] = 1
            offset = encode(buffer, offset + 2, closed)
            continue
        chain = chains[depth]
        size = min(62, count)
        whole, half, length = pack(odd, size, left + 1, free, rows, joint, chain, aux, cfg)
        if (
            depth <= cfg[10]
            and (length >= cfg[14] or depth <= cfg[24])
            and 0 < length <= 62
            and (size > left + 1 or cfg[20])
        ):
            whole, half, length = reprice(
                odd, size, left + 1, free, layout, joint, chain, aux, cfg, whole, half, length, work, costs, table
            )
        if cfg[15]:
            stats[0, idx if not level else root[0]] += 1
            stats[depth, 0 if length == 0 else 1 if length > cfg[6] else 2] += 1
            if not level:
                root[0] = idx
        if not length:
            offset = emit(buffer, offset, odd, whole, half)
            continue
        row = -1
        if length > cfg[6] or (depth <= cfg[7] and length >= cfg[9]):
            row = choose(odd, size, free, layout, joint, aux, cfg, depth, chain, length, table)
        if row >= 0:
            buffer[offset] = 16
            offset = encode(buffer, offset + 1, row)
            places = free[row]
            length = 0
            whole, half = 0, 0
            while places:
                chain[length] = rows[row, bit_index(places)]
                length += 1
                places &= places - 1
            if not length:
                continue
        for jj in range(sdegree[col]):
            row = scols[col, jj]
            score[row] += 2 - (srows[row, 0] == col)
        sizes[depth] = count
        indices[depth] = 0
        lengths[depth] = length
        words[depth], halves[depth] = whole, half
        level = depth
    return level, offset


def defaults(layout):
    rows, cols, degree, width = layout
    cfg = np.zeros(32)
    # empirical settings of the tree search: depth limits, cost exponents and size thresholds
    cfg[:7] = [1, 0, 3, 0.72, 0.063, 0.55, 18]
    return cfg


@njit(cache=True, no_cfunc_wrapper=True)
def routes(cols, joint):
    result = np.zeros((len(cols), len(joint)), np.uint16)
    for col in range(len(cols)):
        for jj in range(4):
            row = cols[col, jj]
            if row >= 0:
                for kk in range(len(joint)):
                    result[col, kk] |= joint[kk, row]
    return result


def make(check, stab, syms):
    check, stab = np.ascontiguousarray(check), np.ascontiguousarray(stab)
    generators = list(syms)
    tree = Tree(check, stab, generators, label_matrix(stab), 1.0, 0.001)
    degree = tree.layout[2]
    tree.cfg[0] = 2
    if degree.min() == degree.max():
        tree.cfg[2:5] = [7, 1.35, 0.215]
        tree.cfg[10:15] = [12, 1.0, 0.17, 0.5, 2]
        tree.cfg[16:25] = [2, 0.25, 0, 1, 1, 0.25, 0, 1, 7]
        if degree[0] == 4:
            tree.cfg[16] = 3
            tree.cfg[26] = 1
            if tree.layout[3].mean() * 3.0 / len(check) < 0.16:
                tree.cfg[24] = 0
                tree.cfg[2:5] = [7, 1.4, 0.23]
                tree.cfg[21] = 0.15
            else:
                tree.cfg[26] = 0
                tree.cfg[2:5] = [7, 1.5, 0.21]
                tree.cfg[21] = 0.20
                tree.cfg[13] = 1.0
        if degree[0] == 4 and 3 <= len(tree.starts) <= 17 and check.size < 1000000:
            winner, best = tree, 1.0e20
            for col in tree.order[tree.starts[:-1]]:
                other = Tree(check, stab, generators, tree.labels, 1.0, 0.001, int(col))
                other.cfg[:] = tree.cfg
                other.cfg[15] = 1
                size = len(next(other.level(10)))
                other.cfg[15] = 0
                if not other.done or other.witness is not None:
                    break
                cost = other.stats[0, 0] + size * 0.012
                if cost < best:
                    winner, best = other, cost
            tree = winner
    else:
        tree.cfg[2:5] = [4, -0.4, 0.1]
        tree.cfg[10:15] = [9, 0.82, 0.14, 0.5, 2]
        tree.cfg[16] = 1
    return tree


class Tree:
    def __init__(self, mat, stabilizers, gens, labels, column_price=0.0, penalty=0.0, first=-1):
        order, starts = roots(mat, gens, column_price, penalty, first)
        self.header = header(mat, order, gens)
        self.split = bytes((19,)) + numbers([len(gens)]) + numbers(range(len(gens)))
        self.order = order
        self.starts = starts
        self.layout = csr(mat, order)
        self.stab = csr(stabilizers, order)
        self.cfg = defaults(self.layout)
        self.labels = labels
        self.buffer = np.empty(1024 * 512, np.uint8)
        self.masks, self.joint = positions(*self.layout)
        if np.all(self.layout[2] == 4):
            self.table = routes(self.layout[1], self.joint)
        else:
            self.table = paths(*self.layout).astype(np.uint16)
        self.aux = tuple(
            np.zeros(length, np.int64) for length in (64, 64, 64, len(mat), max(64, len(order)), len(order), 64)
        )

    def level(self, target):
        self.done = target == 0
        if target == 0:
            self.witness = None
            yield numbers((1, 0)) + self.split + bytes((2,))
            return
        rows, cols, degree, width = self.layout
        size = target + 2
        free = np.left_shift(1, width.astype(np.int64)) - 1
        score = np.zeros(len(self.stab[0]), np.int32)
        flip = np.zeros(len(rows), np.int64)
        synd = np.empty((size, min(len(rows), size * int(degree.max())) + 1), np.int32)
        chains = np.empty((size, 64), np.int32)
        sizes, indices, lengths, selected, whole, half, root = (np.zeros(size, np.int64) for _ in range(7))
        self.stats = np.zeros((size, max(4, len(self.starts))), np.int64)
        self.witness = None
        lengths[0] = len(self.starts) - 1
        state = free, score, flip, synd, sizes, chains, indices, lengths, selected, whole, half, root
        start = numbers((1, target)) + self.split
        depth = 0
        while depth >= 0:
            depth, used = walk(
                target,
                depth,
                self.layout,
                self.stab,
                self.masks,
                self.joint,
                self.labels,
                self.order,
                self.starts,
                state,
                self.buffer,
                self.aux,
                self.cfg,
                self.table,
                self.stats,
            )
            if depth < -1:
                self.witness = selected[1:-depth].tolist()
            self.done = depth < 0
            yield start + self.buffer[:used].tobytes()
            start = b""
