"""The compiled proof search of class_split.

grow proves one level below a SPLIT_SYM root over the qubit orbits. Below each orbit representative it splits on the
logical classes (SPLIT_CLASS) and, when the header declares the ring terms of the stream module, closes the first
class at once by CLOSE_PROJ. It branches on odd checks and single qubits and closes nodes by CLOSE_STAB with one
stabilizer, by CLOSE_PACK, and by CLOSE_LP with class terms (allocation.allocate). Tree builds the tables and the
header and runs one level at a time.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .linear import sparse
from .allocation import allocate, configuration, emit, table
from .library import book
from .stream import header, record, varint, prepare


@njit(cache=True, no_cfunc_wrapper=True)
def layout(rows, cols, degree, partitions, order):
    ptr, ids = rows
    start, linked = cols
    width = np.diff(ptr).copy()
    score = np.zeros(len(degree))
    for col in range(len(degree)):
        for offset in range(start[col], start[col + 1]):
            score[col] += 1.0 / width[linked[offset]]
    remaining = np.ones(len(partitions) - 1, np.uint8)
    priority = np.empty(len(remaining), np.int64)
    for idx in range(len(remaining)):
        best = -1.0
        winner = -1
        for group in range(len(remaining)):
            if remaining[group]:
                col = order[partitions[group]]
                value = score[col] + 2.0 * degree[col]
                if value > best:
                    best, winner = value, group
        priority[idx] = winner
        remaining[winner] = 0
        for rank in range(partitions[winner], partitions[winner + 1]):
            col = order[rank]
            for offset in range(start[col], start[col + 1]):
                row = linked[offset]
                width[row] -= 1
                if width[row]:
                    change = 1.0 / (width[row] * (width[row] + 1))
                    for pos in range(ptr[row], ptr[row + 1]):
                        score[ids[pos]] += change
    return priority


@njit(cache=True, no_cfunc_wrapper=True)
def by_rank(csr, rank):
    ptr, ids = csr
    for row in range(len(ptr) - 1):
        for offset in range(ptr[row] + 1, ptr[row + 1]):
            col = ids[offset]
            pos = offset
            while pos > ptr[row] and rank[ids[pos - 1]] > rank[col]:
                ids[pos] = ids[pos - 1]
                pos -= 1
            ids[pos] = col


@register_jitable(cache=True, no_cfunc_wrapper=True)
def branch(odd, length, rows, cols, occupied, blocked, price, marked, hits, supports, size, bias, gain):
    ptr, ids = rows
    start, linked = cols
    lowest = 1 << 50
    winner = -1
    for idx in range(length):
        row = odd[idx]
        cost = 0
        volume = 0.0
        for pos in range(ptr[row], ptr[row + 1]):
            col = ids[pos]
            if not blocked[col]:
                volume += bias[col]
        for pos in range(ptr[row], ptr[row + 1]):
            col = ids[pos]
            if blocked[col] == 0:
                weight = price[col]
                for offset in range(marked[0][col], marked[0][col + 1]):
                    star = marked[1][offset]
                    if hits[star] + 2 - int(supports[star] == col) >= size[star]:
                        weight = 1
                        break
                if weight > 1:
                    impact = -volume
                    for offset in range(start[col], start[col + 1]):
                        other = linked[offset]
                        if other == row:
                            continue
                        if occupied[other]:
                            weight //= 2
                        else:
                            for slot in range(ptr[other], ptr[other + 1]):
                                point = ids[slot]
                                if point != col and not blocked[point]:
                                    impact += bias[point]
                    cost += gain * impact
                cost += weight
        if cost < lowest:
            lowest, winner = cost, row
    return winner


@njit(cache=True, no_cfunc_wrapper=True)
def grow(buf, bound, geometry, state, scratch, classes, lpwork, config, stats):
    rows, cols, marked, supports, size, coords, order, cuts, price, bias = geometry
    path, cursor, limits, trail, counts, parity, positions, blocked, hits, frames, removed = state
    pack, used, occupied = scratch
    ptr, ids = rows
    start, linked = cols
    active = classes[0]
    depth, root, label = frames[0], frames[1], frames[2]
    pos = 0
    while pos < len(buf) - 32768:
        if depth == 0:
            if label + 1 < active and label >= 0:
                label += 1
            else:
                if root >= 0:
                    for rank in range(cuts[root], cuts[root + 1]):
                        blocked[order[rank]] = -1
                root += 1
                if root + 1 == len(cuts):
                    return pos, 1
                label = -1
            col = order[cuts[root]]
        else:
            col = -1
            while cursor[depth] < limits[depth]:
                choice = ids[cursor[depth]]
                cursor[depth] += 1
                if blocked[choice] == 0:
                    col = choice
                    break
            if col < 0:
                repeat = trail[depth] < 0
                if not repeat:
                    for offset in range(ptr[trail[depth]], limits[depth]):
                        choice = ids[offset]
                        if blocked[choice] == depth + 1:
                            blocked[choice] = 0
                    for idx in range(1, removed[depth, 0] + 1):
                        blocked[removed[depth, idx]] = 0
                    removed[depth, 0] = 0
                depth -= 1
                parent = path[depth]
                for offset in range(marked[0][parent], marked[0][parent + 1]):
                    star = marked[1][offset]
                    hits[star] -= 2 - int(supports[star] == parent)
                for offset in range(start[parent], start[parent + 1]):
                    row = linked[offset]
                    if parity[row]:
                        counts[0] -= 1
                        last = counts[counts[0] + 1]
                        counts[positions[row]] = last
                        positions[last] = positions[row]
                    else:
                        counts[0] += 1
                        counts[counts[0]] = row
                        positions[row] = counts[0]
                    parity[row] ^= 1
                if not repeat:
                    continue
                col = parent
        path[depth] = col
        depth += 1
        blocked[col] = depth
        budget = bound - depth
        length = counts[0]
        for offset in range(start[col], start[col + 1]):
            row = linked[offset]
            if parity[row]:
                last = counts[length]
                counts[positions[row]] = last
                positions[last] = positions[row]
                length -= 1
            else:
                length += 1
                counts[length] = row
                positions[row] = length
            parity[row] ^= 1
        counts[0] = length
        closing = -1
        for offset in range(marked[0][col], marked[0][col + 1]):
            star = marked[1][offset]
            hits[star] += 2 - int(supports[star] == col)
            if hits[star] >= size[star]:
                closing = star
        stats[0, depth] += 1
        if label >= 0:
            stats[4, label] += 1
        if length == 0:
            for chunk in range(coords.shape[1]):
                value = np.uint64(0)
                for step in range(depth):
                    value ^= coords[path[step], chunk]
                if value:
                    return pos, -depth
        elif budget > 0:
            if closing >= 0:
                buf[pos] = 36
                buf[pos + 1] = 1
                pos = emit(buf, pos + 2, closing)
            else:
                if depth == 1 and active and label < 0:
                    buf[pos] = 20
                    pos += 1
                    if len(lpwork[-2]):
                        buf[pos] = 40
                        buf[pos + 1] = 0
                        pos += 2
                    label = 0
                packed = 0
                total = 0
                overlap = -1
                if length > budget or (active and budget - length < len(config)):
                    for idx in range(1, length + 1):
                        row = counts[idx]
                        fits = True
                        for offset in range(ptr[row], ptr[row + 1]):
                            if used[ids[offset]]:
                                overlap = offset
                                fits = False
                                break
                        if fits:
                            pack[packed] = row
                            packed += 1
                            if packed > budget:
                                break
                            for offset in range(ptr[row], ptr[row + 1]):
                                choice = ids[offset]
                                if blocked[choice] == 0:
                                    used[choice] = 1
                                    occupied[total] = choice
                                    total += 1
                    for idx in range(total):
                        used[occupied[idx]] = 0
                if packed > budget:
                    buf[pos] = 32
                    pos = emit(buf, pos + 1, packed)
                    for idx in range(packed):
                        pos = emit(buf, pos, pack[idx])
                else:
                    result = -1
                    missing = budget - packed
                    if active and missing <= 18:
                        stats[1, missing] += 1
                        result = allocate(
                            buf,
                            pos,
                            label,
                            path,
                            depth,
                            blocked,
                            pack,
                            packed,
                            occupied,
                            total,
                            missing,
                            len(ptr) - 1,
                            classes,
                            lpwork,
                            config,
                        )
                    if result >= 0:
                        stats[2, missing] += 1
                        stats[3, depth] += 1
                        pos = result
                    elif overlap >= 0 and removed[depth, 0] < removed.shape[1] - 1:
                        buf[pos] = 18
                        pos = emit(buf, pos + 1, ids[overlap])
                        removed[depth, 0] += 1
                        removed[depth, removed[depth, 0]] = ids[overlap]
                        trail[depth] = -1
                        cursor[depth] = overlap
                        limits[depth] = overlap + 1
                        continue
                    else:
                        row = branch(
                            counts[1:],
                            length,
                            rows,
                            cols,
                            parity,
                            blocked,
                            price,
                            marked,
                            hits,
                            supports,
                            size,
                            bias[label],
                            lpwork[-1][5],
                        )
                        buf[pos] = 16
                        pos = emit(buf, pos + 1, row)
                        trail[depth] = row
                        cursor[depth] = ptr[row]
                        limits[depth] = ptr[row + 1]
                        continue
        trail[depth] = 0
        cursor[depth] = 0
        limits[depth] = 0
    frames[0], frames[1], frames[2] = depth, root, label
    return pos, 0


class Tree:
    def __init__(self, main, side, generators, orbits):
        self.check = main
        self.side = side
        self.generators = generators
        self.size = main.size
        self.rows = len(main.matrix)
        self.stars = len(side.matrix)
        rows = (main.csr[0], main.csr[1].copy())
        cols = sparse(main.matrix.T)
        marked = sparse(side.matrix.T)
        groups = np.cumsum([0] + list(map(len, orbits)), dtype=np.int64)
        order = np.concatenate(orbits).astype(np.int64)
        group_order = layout(rows, cols, main.degree, groups, order)
        orbits = [orbits[idx] for idx in group_order]
        cuts = np.cumsum([0] + list(map(len, orbits)), dtype=np.int64)
        ordered = np.concatenate(orbits).astype(np.int64)
        self.priority = ordered.copy()
        rank = np.argsort(self.priority)
        by_rank(rows, rank)
        supports = np.full(self.stars, -1, np.int64)
        for star in range(self.stars):
            ptr, ids = side.csr
            support = ids[ptr[star] : ptr[star + 1]]
            if len(support):
                supports[star] = support[np.argmin(rank[support])]
        price = np.maximum(2, 256 >> np.minimum(7, main.degree.astype(np.int64)))
        self.geometry = rows, cols, marked, supports, np.diff(side.csr[0]), side.coords, ordered, cuts, price
        self.buf = np.empty(262144, np.uint8)
        self.config = configuration()
        self.scratch = np.empty(self.rows, np.int64), np.zeros(self.size, np.uint8), np.empty(self.size, np.int64)
        self.lower = 0
        self.upper = self.size + 1
        self.step = 2 if main.even else 1
        self.configure([])

    def configure(self, library, copies=6):
        self.classes = book(self.size, library)
        bias = np.zeros((max(1, len(library)), self.size))
        for label, group in enumerate(library):
            counts = np.bincount(np.concatenate([batch.ravel() for batch in group.batches]), minlength=self.size)
            bias[label] = counts / counts.mean() - 1.0
        self.geometry = (*self.geometry[:9], bias)
        shells = prepare(self.geometry, 2**22 - len(self.classes[3]), copies if library else 0)
        self.head = header(self.check.matrix, self.priority, self.generators, library, [], self.classes, shells)
        self.work = (
            np.empty(self.size, np.int32),
            np.empty(self.classes[-1].shape[-1], np.uint64),
            np.empty(4096, np.int64),
            np.empty(self.size, np.int32),
            table(),
            np.empty(self.size),
        )
        self.work += (
            np.empty_like(self.work[1]),
            np.empty(self.rows, np.int32),
            self.geometry[0],
            np.empty((512, 2), np.int32),
            shells,
            np.array([0.855, 0.28, 6.0, 12.0, 0.16, 8.0, 0.2, 0.08]),
        )
        self.work = (*self.work[:-1], np.empty_like(self.classes[-1][:, 0, :]), self.work[-1])

    def level(self, ctx, sector, bound):
        if bound >= self.size:
            return 0
        arrays = [np.zeros(bound + 1, np.int64) for _ in range(4)]
        state = (
            *arrays,
            np.zeros(self.rows + 1, np.int64),
            np.zeros(self.rows, np.uint8),
            np.empty(self.rows, np.int64),
            np.zeros(self.size, np.int64),
            np.zeros(self.stars, np.int64),
            np.array([0, -1, -1], np.int64),
        )
        state += (np.zeros((bound + 1, 32), np.int64),)
        self.stats = np.zeros((5, max(64, bound + 1)), np.int64)
        self.volume = 0
        if self.head:
            ctx.proof(sector, self.head)
            self.head = None
        ctx.proof(sector, b"\x01" + varint(bound) + b"\x13" + record(range(len(self.generators))))
        while True:
            end, status = grow(
                self.buf, bound, self.geometry, state, self.scratch, self.classes, self.work, self.config, self.stats
            )
            self.volume += end
            if status < 0:
                ctx.submit_if_better(sector, arrays[0][:-status].copy())
                self.upper = min(self.upper, -status)
            if status:
                self.buf[end] = 2 if status == 1 else 3
                if status == 1:
                    self.lower = bound + self.step
                end += 1
            ctx.proof(sector, self.buf[:end].tobytes())
            if status:
                return status
            if ctx.time_left() <= 0.0:
                return 0
