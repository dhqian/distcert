"""Level loop of the mixed_weight search. Solver sets up the qubit order, the header and the bit masks, and layer()
proves one level, writing LEVEL, SPLIT_SYM over all symmetries, the subtree of every orbit group and END, or ABORT with
the counterexample submitted as an upper bound. run() (called by prover.packing) and run_short() (called by the runner)
choose the sequence of levels; run_short() may also compare a few shuffled orders of the orbit groups (race)."""

import numpy as np

from .prepare import basis, contains, row_pairs, neighbors, packbits, priority, reach, varint, price_table, layout
from .search import walk
from .shell import extend, select_shells, short_covers, declare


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
        self.buffer = np.empty(262144 + 64 * (rows.shape[1] + self.size + 4), np.uint8)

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
        pending = bytearray(b"\x01" + varint(level) + self.split)
        state = np.zeros(3, np.int64)
        stats = np.zeros(32, np.int64)
        total = len(pending)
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
                    self.buffer,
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
                    pending.extend(memoryview(self.buffer)[:length])
                    if len(pending) >= chunk:
                        ctx.proof(bytes(pending))
                        pending.clear()
                if status == 1:
                    break
                if status == 2:
                    if self.reducer is None:
                        self.reducer = basis(self.stab)
                    support = stack[2][: state[2]]
                    if not contains(self.reducer, sum(1 << int(bit) for bit in support)):
                        pending.append(3)
                        ctx.proof(bytes(pending))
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
        pending.append(2)
        ctx.proof(bytes(pending))
        return int(stats[0]) + 1


def dense(rows, size):
    matrix = np.zeros((len(rows), size), np.uint8)
    valid = np.arange(1, rows.shape[1]) <= rows[:, 0, None]
    matrix[np.repeat(np.arange(len(rows)), rows[:, 0]), rows[:, 1:][valid]] = 1
    return matrix


def run(ctx, fixed, groups, syms, target, visits):
    size = len(fixed[1])
    light = target < 12
    solver = Solver(dense(fixed[0], size), dense(fixed[2], size), groups, syms, light)
    ctx.proof(solver.head)
    if light:
        target = 13 if visits * 12.0e-6 < 0.094 - ctx.elapsed() else 12
        visits = solver.layer(target, ctx, light=True)
        ctx.log("quick", target, visits, ctx.elapsed())
        if not visits or target + 1 >= ctx.upper_bound or ctx.time_left() <= 0:
            return
        solver.shell, solver.head = extend(solver.data, solver.order, syms, solver.edges, False)
        solver.paths.clear()
        ctx.proof(solver.head)
    jump = 1
    for stride, scale in ((3, 21), (2, 8)):
        if visits * scale * 1.12e-6 < 0.98 - ctx.elapsed():
            jump = stride
            break
    first = min(ctx.upper_bound - 1, target + jump)
    for level in range(first, ctx.upper_bound):
        nodes = solver.layer(level, ctx)
        ctx.log("mixed_weight", level, nodes, ctx.elapsed())
        if not nodes or ctx.time_left() <= 0:
            break


def race(ctx, initial, check, stab, groups, syms, sparse, level, visits):
    best = initial
    volume = initial.high_volume
    rng = np.random.default_rng(15)
    count = 0
    for index in range(10):
        if ctx.elapsed() + visits * 17.0e-6 >= 0.88 or ctx.elapsed() >= 0.34:
            break
        shuffled = [groups[pos] for pos in rng.permutation(len(groups))]
        other = Solver(check, stab, shuffled, syms, sparse=sparse)
        if other.head is None:
            break
        other.paths = initial.paths
        size = other.layer(level, ctx, preview=volume)
        count += 1
        if size < volume:
            best, volume = other, size
    ctx.log("priority", count, initial.high_volume, volume, ctx.elapsed())
    if best is not initial:
        ctx.proof(best.head)
    return best


def run_short(ctx, check, stab, groups, syms, sparse):
    solver = Solver(check, stab, groups, syms, sparse=sparse)
    if solver.head is None:
        return False
    ctx.proof(solver.head)
    end = ctx.upper_bound - 1
    level = min(end, 11 if ctx.elapsed() > 0.045 else 12)
    visits = solver.layer(level, ctx)
    ctx.log("short", level, visits, ctx.elapsed())
    if not visits or end <= level or ctx.time_left() <= 0:
        return True
    if (
        level == 12
        and end > 15
        and len(groups) > 8
        and solver.high_volume > 65536
        and np.all(solver.degree[: np.count_nonzero(solver.degree > 3)] > 3)
    ):
        solver = race(ctx, solver, check, stab, groups, syms, sparse, level, visits)
    first = 15 if ctx.elapsed() + visits * (17.0e-6 if level == 12 else 42.0e-6) < 0.94 else 14
    level = min(end, first)
    previous = 0
    while level <= end:
        visits = solver.layer(level, ctx)
        elapsed = ctx.elapsed()
        ctx.log("short", level, visits, elapsed)
        if not visits or ctx.time_left() <= 0:
            break
        jump = 1
        if level + 2 == end and previous and 3 < elapsed < 7:
            growth = max(2.0, visits / previous)
            if elapsed + visits * growth**2 * 2.0e-6 < 30.4:
                jump = 2
        previous = visits
        level += jump
    return True


def warmup(ctx):
    stab, check = ctx.toy_codes()["steane"]
    solver = Solver(check, stab, [[bit] for bit in range(check.shape[1])], [])
    solver.layer(2, ctx)
    rows, columns = solver.data[:2]
    layout(columns, len(rows), rows.shape[1], 20, solver.stabilizers[0], len(stab))
    short_covers(rows[:0], columns, 1)
    masks, pairs = solver.data[2:]
    solver.data = rows, columns, np.pad(masks, ((0, 0), (0, 8))), pairs
    words, sources, offset = solver.shell
    solver.shell = np.pad(words, ((0, 0), (0, 8))), sources, offset
    solver.compact = (0,) * 20
    solver.layer(2, ctx)
    select_shells(np.zeros((0, 7), np.int32), np.zeros((0, 4), np.int32), np.zeros(0, bool), 1, 0)
