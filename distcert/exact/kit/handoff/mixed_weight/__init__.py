"""Lower-bound certificates for one sector by a depth-first search with packing closures (Solver).

The layout-5 certificate header declares as extra checks the sums of two checks that share a qubit and small sums
of neighbouring checks (shells). Solver.layer(W, ctx) writes the tree of level W, whose root is a SPLIT_SYM over the
declared symmetries, through ctx.proof, and reports a nontrivial logical of weight <= W found on the way through
ctx.submit.
"""

import numpy as np
from .prepare import basis, contains, row_pairs, neighbors, packbits, priority, reach, varint, price_table, layout
from .search import walk
from .prepare import extend, select_shells, short_covers, declare

__all__ = ["Solver", "select_shells"]


class Solver:
    def __init__(self, check, stab, groups, sym, light=False, sparse=None):
        self.count, self.size = check.shape
        self.short = sparse is not None
        if self.short:
            rows, columns, stab_cols = sparse
        else:
            rows, columns = neighbors(check), neighbors(check.T)
        order, offsets = priority(groups, columns, rows)
        self.order = order
        self.offsets = offsets.tolist()
        self.stab = stab[:, order]
        self.reducer = None
        columns = columns[order]
        self.degree = columns[:, 0]
        pairs, edges, total = row_pairs(columns, self.count)
        self.edges = edges[:total]
        if self.short:
            self.head = None
            quota = min(16, (128 * self.count - 2 * total) // (6 * self.count))
            if quota < 4:
                return
            stab_cols = stab_cols[order]
            width = 12 if self.size <= 12 * 64 else 20
            rows, masks, thresholds = layout(columns, self.count, rows.shape[1], width, stab_cols, len(stab))
            sources = short_covers(rows, columns, quota)
            if sources is None:
                return
            self.shell, self.head = declare(masks, sources, order, sym, self.edges)
            # empirical settings of search.py and packing.py: switches, path-cost weights and limits
            self.config = np.array([1, 1, 0, -120, 15, 10, 2, 1, len(self.offsets), 4, 24, 2, 16, 0, 3, 0], np.int64)
        else:
            check = check[:, order]
            rows, masks = neighbors(check), packbits(check)
            stab_cols = neighbors(self.stab.T)
            thresholds = np.zeros((len(stab), 2), np.int32)
            thresholds[:, 0] = self.stab.sum(axis=1)
            thresholds[:, 1] = np.argmax(self.stab, axis=1)
            self.shell, self.head = extend((rows, columns, masks, pairs), order, sym, self.edges, light)
            self.config = np.array([1, 1, 8, 0, 14, 42, 4, 1, 16, 1, 7, 2, 16, 0, 3, 0], np.int64)
        self.data = rows, columns, masks, pairs
        self.compact = (0,) * masks.shape[1]
        self.stabilizers = stab_cols, thresholds, order
        self.split = b"\x13" + varint(len(sym)) + b"".join(map(varint, range(len(sym))))
        self.paths = {}
        capacity = (1 << 20) if self.short else 262144
        self.buffer = np.empty(capacity + 262144 + 64 * (rows.shape[1] + self.size + 4), np.uint8)

    def layer(self, level, ctx, observe=None, light=False, preview=0):
        size, count = self.size, self.count
        rows, columns, masks, pairs = self.data
        width = masks.shape[1]
        odd = np.empty(count, np.int32)
        parity = np.full(count, -1, np.int32)
        fixed = np.zeros(size, np.uint8)
        free = np.full(width, np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64)
        active = odd, parity, free, fixed
        counters = np.zeros(len(self.stab), np.int32), np.zeros(size, np.uint8)
        work = (
            np.empty(width, np.uint64),
            np.empty(count + level + 2, np.int32),
            np.empty(count, np.int32),
            np.empty(rows.shape[1], np.int32),
        )
        children = np.empty((size + 2, max(3, rows.shape[1])), np.int32)
        stack = (
            children,
            np.zeros(size + 2, np.int32),
            np.empty(level + 1, np.int32),
            np.empty((size + 2, level + 1), np.int32),
        )
        prefix = b"\x01" + varint(level) + self.split
        pending = len(prefix)
        stream = memoryview(self.buffer)
        stream[:pending] = prefix
        state = np.zeros(3, np.int64)
        stats = np.zeros(32, np.int64)
        total = pending
        self.high_volume = 0
        refresh = max(1, int(self.config[8]), len(self.offsets) * count**2 * 6 // (100 << 20) + 1)
        high_config = self.config.copy()
        chunk = 262144
        if light:
            refresh = len(self.offsets)
        if self.shell[2]:
            high_config[0] = 6
            if self.short:
                high_config[3] = -40
                if level > 16:
                    high_config[3] = -10
                    high_config[15] = -30
                    chunk = 1 << 20
        for index, start in enumerate(self.offsets[:-1]):
            if self.degree[start] == 3 and not self.high_volume:
                self.high_volume = total
                if preview:
                    return total
            branch_config = high_config if self.degree[start] > 3 else self.config
            if index == 0 or not light and self.config[12] and index % 4 == 0:
                prices = price_table(rows, columns, start, self.config)
            if index % refresh == 0:
                if start not in self.paths:
                    costs = reach(rows, columns, start, light)
                    self.paths[start] = sum(costs[:, :, step] * int(self.config[4 + step]) for step in range(3))
                paths = self.paths[start]
            state[0] = 0
            children[0, 0] = 1
            children[0, 1] = start
            stack[1][0] = 0
            while True:
                length, status = walk(
                    self.data,
                    self.stabilizers,
                    active,
                    counters,
                    work,
                    stack,
                    level,
                    self.buffer[pending:],
                    state,
                    self.compact,
                    branch_config,
                    stats,
                    paths,
                    self.shell,
                    prices,
                )
                total += length
                if preview:
                    if total >= preview or status == 2:
                        return preview
                else:
                    pending += length
                    if pending >= chunk:
                        ctx.proof(bytes(stream[:pending]))
                        pending = 0
                if status == 1:
                    break
                if status == 2:
                    if self.reducer is None:
                        self.reducer = basis(self.stab)
                    support = stack[2][: state[2]]
                    if not contains(self.reducer, sum(1 << int(bit) for bit in support)):
                        stream[pending] = 3
                        ctx.proof(bytes(stream[: pending + 1]))
                        ctx.submit(self.order[support].tolist())
                        return 0
                if ctx.time_left() < 0:
                    return 0
            if observe is not None:
                observe(start, self.degree[start], stats, total)
            stop = self.offsets[index + 1]
            fixed[start:stop] = 1
            for bit in range(start, stop):
                free[bit >> 6] ^= np.uint64(1 << (bit & 63))
        if preview:
            return preview
        stream[pending] = 2
        ctx.proof(bytes(stream[: pending + 1]))
        return int(stats[0]) + 1
