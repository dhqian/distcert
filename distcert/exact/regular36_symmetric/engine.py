"""The compiled depth-first proof search of regular36_symmetric.

run walks the tree of one level below one orbit representative and writes its records: branching on odd checks and on
single qubits, closure by packings of odd checks (with extra checks or class terms when available), and closure by a
stabilizer that has more than half of its qubits in In. Tree holds the reindexed incidence tables and the search
options, and search runs one level over all qubit orbits.
"""

import numpy as np
from numba import njit
from .geometry import incidence, encode, header, eliminate, span
from .periphery import banks, candidates, pop
from .decision import prepare, decide, low
from .archive import atlas, record, WORDS


@njit(inline="always", cache=True)
def emit(data, ptr, value):
    second = value >= 128
    data[ptr] = value | (second << 7)
    data[ptr + 1] = value >> 7
    return ptr + 1 + second


@njit(inline="always", cache=True)
def switch(vertex, cols, positions, free):
    for idx in range(3):
        free[cols[vertex, idx]] ^= positions[vertex, idx]


@njit(inline="always", cache=True)
def toggle(vertex, cols, positions, free, live):
    switch(vertex, cols, positions, free)
    live[vertex // 64] ^= np.uint64(1) << np.uint64(vertex % 64)


@njit(cache=True, inline="always")
def adjust(vertex, delta, board, positions, weights, blocked, counts, flags):
    rows, cols, grows, gcols = board
    for idx in range(3):
        number = gcols[vertex, idx]
        old = counts[number]
        score = old + delta * weights[vertex, idx]
        counts[number] = score
        if max(old, score) == 4:
            for offset in range(1, 6):
                target = grows[number, offset]
                flags[target] += delta
                if flags[target] == (1 if delta > 0 else 0):
                    switch(target, cols, positions, blocked)


@njit(cache=True, inline="always")
def write_pack(data, pos, output, need, remap):
    data[pos] = 32
    data[pos + 1] = need
    pos += 2
    for index in range(need):
        pos = emit(data, pos, remap[output[index]])
    return pos


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def run(
    target,
    data,
    stack,
    board,
    tables,
    order,
    remap,
    original,
    bank,
    options,
    samples,
    stats,
    extra,
    archive,
    scratch,
    trial,
    marks,
    work,
):
    rows, cols, grows, gcols = board
    positions, weights, shared, paths, relation, routes, distance = tables
    active, degree, branch, path, pending, initial, schedule, packs, free, blocked, counts, flags, live, state = stack
    ptr = 0
    level = state[0]
    while ptr < len(data) - 512:
        mode = branch[level]
        if pending[level] == 0:
            if not level:
                return ptr, -1
            if mode == -2:
                gap = target - level - degree[level]
                if options[18] and options[18] <= gap <= options[19]:
                    scale = atlas(gap, active[level], np.int64(degree[level]), free, archive, work, options, stats)
                    if scale:
                        ptr = record(
                            data, ptr, active[level], np.int64(degree[level]), work, gap, remap, options, scale
                        )
                        branch[level] = -3
                        continue
                result = decide(
                    target - level,
                    active[level],
                    np.int64(degree[level]),
                    free,
                    blocked,
                    tables,
                    board,
                    bank,
                    schedule[level, initial[level] :],
                    packs[level],
                    scratch,
                    trial,
                    marks,
                    options,
                    archive[0],
                    work[2],
                )
                if result == 100:
                    pending[level] = 1
                    initial[level] += 1
                    continue
                if result < 0:
                    selected = -result - 1
                    data[ptr] = 16
                    ptr = emit(data, ptr + 1, remap[selected])
                    mask = free[selected]
                    pending[level] = pop(np.uint64(mask))
                    while mask:
                        schedule[level, initial[level]] = rows[selected, low(mask)]
                        mask &= mask - 1
                        initial[level] += 1
                    branch[level] = -3
                    continue
                pending[level] = result
                initial[level] += result
                branch[level] = -1
                continue
            if mode < 0:
                if mode != -3:
                    ptr = write_pack(data, ptr, packs[level], target - level + 1, remap)
                for idx in range(initial[level]):
                    toggle(schedule[level, idx], cols, positions, free, live)
            else:
                mask = initial[level]
                while mask:
                    toggle(rows[mode, low(mask)], cols, positions, free, live)
                    mask &= mask - 1
            level -= 1
            adjust(path[level], -1, board, positions, weights, blocked, counts, flags)
            continue
        if mode < 0:
            vertex = schedule[level, initial[level] - pending[level]]
            pending[level] -= 1
            if level and mode != -3:
                data[ptr] = 18
                ptr = emit(data, ptr + 1, order[vertex])
        else:
            mask = pending[level]
            vertex = rows[mode, low(mask)]
            pending[level] = mask & (mask - 1)
        toggle(vertex, cols, positions, free, live)
        path[level] = vertex
        child = level + 1
        budget = target - child
        stats[0, 0] += 1
        closed = -1
        for idx in range(3):
            number = gcols[vertex, idx]
            if options[14] and counts[number] >= 3 and counts[number] <= 4:
                mass = 1 << min(24, max(0, 6 + budget - degree[level]))
                for slot in range(6):
                    adjacent = grows[number, slot]
                    if adjacent == vertex:
                        extra[number, slot] += mass
                    else:
                        for prev in range(level):
                            if path[prev] == adjacent:
                                extra[number, slot] += mass
                                break
            if counts[number] + weights[vertex, idx] >= 6:
                closed = number
                if not options[14]:
                    break
        if closed >= 0 and budget and degree[level] > 3:
            data[ptr] = 36
            data[ptr + 1] = 1
            ptr = emit(data, ptr + 2, original[closed])
            stats[0, 1] += 1
            continue
        count = 0
        incoming = 7
        for idx in range(degree[level]):
            row = active[level, idx]
            bit = relation[vertex, row]
            active[child, count] = row
            count += bit == 0
            incoming ^= bit
        while incoming:
            active[child, count] = cols[vertex, low(incoming)]
            count += 1
            incoming &= incoming - 1
        if count == 0:
            state[0] = level
            return ptr, child
        if budget == 0:
            continue
        if closed >= 0:
            data[ptr] = 36
            data[ptr + 1] = 1
            ptr = emit(data, ptr + 2, original[closed])
            stats[0, 1] += 1
            continue
        degree[child] = count
        active_child = active[child]
        if count == budget and len(samples):
            sample = state[1]
            state[1] += 1
            if sample >= len(samples):
                state[2] = (state[2] * 1664525 + 1013904223) & 4294967295
                sample = (state[2] * (sample + 1)) >> 32
            if sample < len(samples):
                samples[sample, 0] = count
                for idx in range(count):
                    row = active_child[idx]
                    samples[sample, 1 + 2 * idx] = row
                    samples[sample, 2 + 2 * idx] = free[row]
        gap = budget - count
        if options[18] and options[18] <= gap <= options[19]:
            scale = atlas(gap, active_child, count, free, archive, work, options, stats)
            if scale:
                ptr = record(data, ptr, active_child, count, work, gap, remap, options, scale)
                continue
        adjust(vertex, 1, board, positions, weights, blocked, counts, flags)
        result = decide(
            budget,
            active_child,
            count,
            free,
            blocked,
            tables,
            board,
            bank,
            schedule[child],
            packs[child],
            scratch,
            trial,
            marks,
            options,
            archive[0],
            work[2],
        )
        if child == 1 and vertex == 0 and options[17]:
            result = -1 - active_child[options[17] - 1]
        if result == 0:
            ptr = write_pack(data, ptr, packs[child], budget + 1, remap)
            adjust(vertex, -1, board, positions, weights, blocked, counts, flags)
            continue
        level = child
        if result < 0:
            selected = -result - 1
            data[ptr] = 16
            ptr = emit(data, ptr + 1, remap[selected])
            branch[level] = selected
            result = free[selected]
        elif result == 100:
            result = 1
            branch[level] = -2
        else:
            branch[level] = -1
        initial[level] = result
        pending[level] = result
    state[0] = level
    return ptr, 0


def workspace(target, board):
    height = len(board[0])
    size = len(board[1])
    depth = target + 1
    return (
        np.zeros((depth, 3 * depth), np.int32),
        np.zeros(depth, np.int32),
        np.full(depth, -1, np.int32),
        np.zeros(depth, np.int32),
        np.zeros(depth, np.int32),
        np.zeros(depth, np.int32),
        np.zeros((depth, depth * 10), np.int32),
        np.zeros((depth, depth * 3), np.int32),
        np.full(height, 63, np.int32),
        np.zeros(height, np.int32),
        np.zeros(len(board[2]), np.int32),
        np.zeros(size, np.int32),
        np.full(max(WORDS, (size + 63) // 64), np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64),
        np.zeros(4, np.int64),
    )


class Tree:
    def __init__(self, checks, stabs, geo, order, board=None):
        self.generators, _, parts, _, horig, self.original = geo
        inverse = np.argsort(order).astype(np.int32)
        self.parts = [inverse[part] for part in parts]
        self.order = order
        self.remap = np.r_[horig, np.arange(len(checks), 2 * len(checks))]
        self.basis = span(stabs[:, order])
        if board is None:
            board = incidence(checks, 6), incidence(checks.T, 3), incidence(stabs, 6), incidence(stabs.T, 3)

        def reindex(rows, cols, original):
            rank = np.argsort(original).astype(np.int32)
            return np.sort(inverse[rows[original]], axis=1), np.sort(rank[cols[order]], axis=1)

        self.board = (*reindex(*board[:2], horig), *reindex(*board[2:], self.original))
        self.tables = prepare(*self.board)
        # empirical settings of the search, adjusted per level in archive.py
        self.options = np.array([2, 1, 32, 24, 10, 1] + [0] * 32, np.int32)
        self.archive = (
            np.zeros((1, 1, 1), np.int32),
            np.zeros((1, 1), np.uint64),
            np.zeros((1, 1, 1), np.int32),
            np.zeros(1, np.int32),
            np.zeros(1, np.int32),
            np.zeros((1, 1), np.int32),
        )
        self.install(np.empty((0, 6), np.int32))
        self.buffer = np.empty(1 << 18, np.uint8)
        self.extra = np.zeros((len(stabs), 6), np.int64)

    def install(self, sources):
        self.shells = None
        self.options[18] = 0
        self.bank = banks(*self.board[:2], sources)
        self.head = header(self.order, len(self.board[0]), self.generators, self.remap[sources])

    def anchor(self, rounds=10, scale=24):
        rows, cols = self.board[:2]
        heat = np.zeros(len(cols))
        heat[0] = 1.0
        for _ in range(rounds):
            signal = heat[rows].sum(axis=1)
            heat = signal[cols].sum(axis=1) / 18
        charge = np.log(1e-10 + heat[rows].sum(axis=1))
        self.tables[6][:] = ((charge.max() - charge) * scale / max(charge.std(), 1e-6)).round()
        self.options[13] = -1

    def tilt(self):
        rows, cols = self.board[:2]
        price = self.tables[6]
        root = cols[0]
        original = price[root]
        first = root[np.argmax(original - self.options[12] * np.arange(3))]
        heat = np.zeros(len(cols))
        heat[rows[first]] = 1.0
        heat[0] = 0.0
        for _ in range(9):
            heat = heat[rows].sum(axis=1)[cols].sum(axis=1) / 18
        signal = np.log(1e-10 + heat[rows].sum(axis=1))
        scale = 8 if len(self.parts) <= 2 else 4
        price += np.rint((signal - signal.mean()) * scale / max(signal.std(), 1e-6)).astype(np.int32)
        price[root] = original

    def train(self, repeat=4, bonus=0.3):
        sources = candidates(*self.board[:2], self.samples, min(256, len(self.board[0]) * 2 // 3), repeat, bonus)
        self.install(sources)

    def search(self, target, sink, ntrain=0):
        count = len(self.generators)
        sink(encode([1, target, 19, count, *range(count)]))
        stack = workspace(target, self.board)
        scratch = (np.empty(stack[0].shape[1], np.int32), np.empty(stack[0].shape[1], np.uint8))
        trial = np.empty(8, np.uint64)
        marks = np.empty((16, 2), np.int32)
        work = (
            np.empty(512, np.int32),
            np.empty(16, np.int32),
            np.empty(len(self.board[0]), np.int32),
            np.empty(WORDS, np.uint64),
            stack[-2],
            np.empty(WORDS, np.uint64),
            np.empty(128, np.int32),
            np.empty(WORDS, np.uint64),
        )
        samples = np.zeros((ntrain, 2 * target + 1), np.int32)
        self.stats = np.zeros((13, 8), np.int64)
        self.progress = []
        for slot, part in enumerate(self.parts):
            if self.shells:
                sink(self.shells[slot][0])
            stack[-1][0] = 0
            stack[4][0] = stack[5][0] = 1
            root = int(part.min())
            stack[6][0, 0] = root
            while True:
                size, event = run(
                    target,
                    self.buffer,
                    stack,
                    self.board,
                    self.tables,
                    self.order,
                    self.remap,
                    self.original,
                    self.bank,
                    self.options,
                    samples,
                    self.stats,
                    self.extra,
                    self.archive,
                    scratch,
                    trial,
                    marks,
                    work,
                )
                if size:
                    sink(self.buffer[:size].tobytes())
                if event < 0:
                    break
                if event:
                    support = stack[3][:event]
                    if eliminate(self.basis, sum(1 << int(vertex) for vertex in support)):
                        sink(b"\x03")
                        return self.order[support]
            self.progress.append(int(self.stats[0, 0]))
            if self.shells:
                sink(self.shells[slot][1])
            for vertex in part:
                if vertex != root:
                    stack[8][self.board[1][vertex]] ^= self.tables[0][vertex]
                    stack[-2][vertex // 64] ^= np.uint64(1) << np.uint64(vertex % 64)
        sink(b"\x02")
        self.samples = samples[: int(stack[-1][1])]
        return None
