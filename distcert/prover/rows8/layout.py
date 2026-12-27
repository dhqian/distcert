"""Tables and header of the rows8 search. It builds row and column incidence lists, the automorphisms of the Tanner
graph of H (computed with igraph and kept only if they map every row of G onto a row of G), the priority order of the
orbits, the highest-priority qubit of each row of G, the extra checks formed by two rows that share exactly one qubit,
and the layout-5 header with the order, the extra checks and the symmetries."""

import igraph as ig
import numpy as np
from numba import njit


@njit(cache=True, inline="always")
def emit(out, pos, value):
    while value >= 128:
        out[pos] = value | 128
        value >>= 7
        pos += 1
    out[pos] = value
    return pos + 1


def incidence(sparse):
    from ..packing import sparse as lists

    rows, cols = lists(*sparse[2:5], np.arange(len(sparse[2]) - 1))
    return rows[:, :-1].copy(), cols


@njit(cache=True)
def preserves(stabilizers, gcols, perms):
    tags = np.zeros(len(gcols), np.int32)
    for gen in range(len(perms)):
        tags[:] = -1
        for row in range(len(stabilizers)):
            size = stabilizers[row, 0]
            if not size:
                continue
            for index in range(1, size + 1):
                bit = perms[gen, stabilizers[row, index]]
                tags[bit] = row
            for slot in range(1, gcols[bit, 0] + 1):
                other = gcols[bit, slot]
                if stabilizers[other, 0] != size:
                    continue
                for index in range(1, size + 1):
                    if tags[stabilizers[other, index]] != row:
                        break
                else:
                    break
            else:
                return False
    return True


def automorphisms(rows, cols, stabilizers, gcols):
    width = len(cols)
    colors = [0] * width + [1] * len(rows)
    edges = zip(rows[:, 1:].ravel().tolist(), np.repeat(np.arange(len(rows)) + width, rows[:, 0]).tolist())
    graph = ig.Graph(len(colors), list(edges))
    generators = graph.automorphism_group(color=colors, sh="fs")
    trial = np.asarray([perm[:width] for perm in generators[:256]], np.int32).reshape(-1, width)
    if preserves(stabilizers, gcols, trial):
        return trial
    return np.empty((0, width), np.int32)


@njit(cache=True)
def local_paths(rows, cols):
    count = len(rows)
    near = np.zeros((count, count), np.int16)
    spread = np.zeros(len(cols), np.int32)
    if cols[:, 0].min() == 3:
        for bit in range(len(cols)):
            if cols[bit, 0] != 3:
                continue
            for left in range(1, 4):
                row = cols[bit, left]
                for right in range(1, 4):
                    if left == right:
                        continue
                    other = cols[bit, right]
                    near[row, other] += 40
                    for slot in range(1, rows[other, 0] + 1):
                        step = rows[other, slot]
                        if bit == step or cols[step, 0] != 3:
                            continue
                        for index in range(1, 4):
                            last = cols[step, index]
                            if last != other:
                                near[row, last] += 40
        for bit in range(len(cols)):
            if cols[bit, 0] == 3:
                first, second, third = cols[bit, 1], cols[bit, 2], cols[bit, 3]
                size = 0
                for dest in range(count):
                    size += int((near[first, dest] | near[second, dest] | near[third, dest]) != 0)
                spread[bit] = size
    return near, spread


@njit(cache=True)
def peel(rows, cols, perms, spread):
    width = len(cols)
    queue = np.empty(width, np.int32)
    starts = np.empty(width + 1, np.int32)
    marked = np.zeros(width, np.int32)
    count = 0
    end = 0
    for bit in range(width):
        if marked[bit]:
            continue
        starts[count] = end
        count += 1
        marked[bit] = 1
        queue[end] = bit
        head = end
        end += 1
        while head < end:
            for gen in range(len(perms)):
                other = perms[gen, queue[head]]
                if not marked[other]:
                    marked[other] = 1
                    queue[end] = other
                    end += 1
            head += 1
    starts[count] = end
    order = np.empty(width, np.int32)
    limits = np.empty(count + 1, np.int32)
    sizes = rows[:, 0].copy()
    remaining = np.arange(count, dtype=np.int32)
    end = 0
    for chosen in range(count):
        best = 1e50
        take = chosen
        for index in range(chosen, count):
            orbit = remaining[index]
            bit = queue[starts[orbit]]
            degree = cols[bit, 0]
            total = 0
            least = rows.shape[1]
            for slot in range(1, degree + 1):
                weight = sizes[cols[bit, slot]]
                total += weight
                least = min(least, weight)
            score = (total + 3 * least) / (degree + 3) - degree * 2 - 0.00001 * spread[bit]
            if score < best:
                best = score
                take = index
        remaining[take], remaining[chosen] = remaining[chosen], remaining[take]
        orbit = remaining[chosen]
        limits[chosen] = end
        for index in range(starts[orbit], starts[orbit + 1]):
            bit = queue[index]
            order[end] = bit
            end += 1
            for slot in range(1, cols[bit, 0] + 1):
                sizes[cols[bit, slot]] -= 1
    limits[count] = end
    return order, limits


@njit(cache=True)
def align(rows, cols, stabilizers, gcols, order):
    cursor = np.zeros(len(rows), np.int32)
    top = np.full(len(stabilizers), -1, np.int32)
    for bit in order:
        for slot in range(1, cols[bit, 0] + 1):
            row = cols[bit, slot]
            cursor[row] += 1
            rows[row, cursor[row]] = bit
        for slot in range(1, gcols[bit, 0] + 1):
            row = gcols[bit, slot]
            if top[row] < 0:
                top[row] = bit
    return top


@njit(cache=True)
def pairs(rows, cols):
    count = len(rows)
    extra = np.empty((64 * count, 2), np.int32)
    labels = np.full((len(cols), cols.shape[1], cols.shape[1]), -1, np.int32)
    used = 0
    for bit in range(len(cols)):
        for left in range(1, cols[bit, 0] + 1):
            first = cols[bit, left]
            for right in range(left + 1, cols[bit, 0] + 1):
                second = cols[bit, right]
                if used == len(extra):
                    break
                shared = 0
                for slot in range(1, rows[first, 0] + 1):
                    other = rows[first, slot]
                    for index in range(1, cols[other, 0] + 1):
                        shared += int(cols[other, index] == second)
                if shared == 1:
                    labels[bit, left, right] = count + used
                    labels[bit, right, left] = count + used
                    extra[used, 0] = first
                    extra[used, 1] = second
                    used += 1
    return labels, extra[:used]


@njit(cache=True)
def pack_head(count, order, perms, extra, more):
    out = np.empty(128 + 5 * (len(order) * (len(perms) + 1) + 3 * len(extra) + more.size), np.uint8)
    pos = emit(out, 0, len(order))
    pos = emit(out, pos, count)
    pos = emit(out, pos, 1)
    for bit in order:
        pos = emit(out, pos, bit)
    pos = emit(out, pos, len(extra) + len(more))
    for index in range(len(extra)):
        pos = emit(out, pos, 2)
        pos = emit(out, pos, extra[index, 0])
        pos = emit(out, pos, extra[index, 1])
    for index in range(len(more)):
        for slot in range(1 + more[index, 0]):
            pos = emit(out, pos, more[index, slot])
    pos = emit(out, pos, len(perms))
    for gen in range(len(perms)):
        for bit in range(len(order)):
            pos = emit(out, pos, perms[gen, bit])
    for slot in range(6):
        pos = emit(out, pos, 0)
    return out[:pos]


def header(count, order, perms, extra, more):
    data = pack_head(count, order, perms, extra, more)
    return b"FDLB\x05" + len(data).to_bytes(4, "little") + data.tobytes()
