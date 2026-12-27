"""Depth-first search of one level for the deg4_pairs search. The children of the root are the orbit groups (the caller
writes the SPLIT_SYM record); search() writes CLOSE_STAB (including the equality case), SPLIT_QUBIT, SPLIT_CHECK and the
packings of deg4_pairs.quad, and returns when the level is done, when the output buffer is nearly full or at a node of
zero syndrome, which the caller tests against the stabilizer space."""

import numpy as np
from numba import njit
from .quad import decide, change_edges, write, unit


@njit(_nrt=False, inline="always")
def toggle(live, graph, bit, count, delta):
    states, odd, positions, hits, left = live
    cols, stabcols, stabdeg, stabsize, first = graph[2:7]
    for slot in range(4):
        row = cols[bit, slot]
        pos = positions[row]
        if pos >= 0:
            count -= 1
            last = odd[count]
            odd[pos] = last
            positions[last] = pos
            positions[row] = -1
        else:
            positions[row] = count
            odd[count] = row
            count += 1
    reject = -1
    for slot in range(stabdeg[bit]):
        row = stabcols[bit, slot]
        hits[row] += delta
        diff = 2 * hits[row] - stabsize[row]
        if diff > 0 or (diff == 0 and states[first[row]] != 1):
            reject = row
    return count, reject


@njit(_nrt=False, cache=True)
def search(graph, order, live, aux, stack, output, limit):
    rows, widths, cols, stabcols, stabdeg, stabsize, first, roots, tags, where = graph
    states, odd, positions, hits, left = live
    frames, children, control = stack
    marks, edge, space, memo = aux
    depth, count, weight, tick = control[0], control[1], control[2], control[3]
    end = 0
    status = 0
    while depth >= 0 and end < len(output) - 65536:
        idx = frames[depth, 0]
        mode = frames[depth, 1]
        total = frames[depth, 2]
        if idx > 0 and not (mode == 1 and idx == 2):
            bit = frames[depth, 3]
            states[bit] = -1
            weight -= 1
            count, discard = toggle(live, graph, bit, count, -1)
            for slot in range(4):
                row = cols[bit, slot]
                marks[row >> 6] ^= unit(row)
            if depth == 0:
                for other in range(roots[idx - 1] + 1, roots[idx]):
                    states[other] = -1
                    change_edges(cols, edge, other)
                    for slot in range(4):
                        left[cols[other, slot]] -= 1
        if idx == total:
            if depth > 0:
                for child in range(total if mode == 0 else 1):
                    bit = children[depth, child]
                    states[bit] = 0
                    change_edges(cols, edge, bit)
                    for slot in range(4):
                        left[cols[bit, slot]] += 1
            depth -= 1
            continue
        frames[depth, 0] = idx + 1
        reject = -1
        if not (mode == 1 and idx == 1):
            bit = roots[idx] if depth == 0 else children[depth, idx]
            frames[depth, 3] = bit
            states[bit] = 1
            weight += 1
            count, reject = toggle(live, graph, bit, count, 1)
            change_edges(cols, edge, bit)
            for slot in range(4):
                row = cols[bit, slot]
                marks[row >> 6] ^= unit(row)
                left[row] -= 1
        tick += 1
        budget = limit - weight
        if count == 0 and budget >= 0:
            status = 2
            break
        if budget <= 0:
            continue
        if reject >= 0:
            output[end] = 36
            output[end + 1] = 1
            end = write(output, end + 2, reject)
            continue
        end, branch = decide(graph, live, aux, count, budget, output, end)
        if branch < 0:
            continue
        depth += 1
        frames[depth, 0] = 0
        if branch >= len(widths):
            bit = branch - len(widths)
            output[end] = 18
            end = write(output, end + 1, order[bit])
            frames[depth, 1] = 1
            frames[depth, 2] = 2
            children[depth, 0] = bit
        else:
            output[end] = 16
            end = write(output, end + 1, branch)
            total = 0
            for offset in range(widths[branch]):
                bit = rows[branch, offset]
                if states[bit] == 0:
                    children[depth, total] = bit
                    total += 1
            frames[depth, 1] = 0
            frames[depth, 2] = total
    control[0] = depth
    control[1] = count
    control[2] = weight
    control[3] = tick
    if depth < 0:
        status = 1
    return end, status


@njit(_nrt=False)
def init_edges(cols, edge):
    for bit in range(len(cols)):
        change_edges(cols, edge, bit)


def allocate(graph):
    rows, widths, cols, stabcols, stabdeg, stabsize, first, roots, tags, where = graph
    size = len(cols)
    count = len(rows)

    def zeros(*shape):
        return np.zeros(shape, np.int32)

    live = (zeros(size), zeros(count), np.full(count, -1, np.int32), zeros(len(stabsize)), widths.copy())
    stack = (zeros(size + 2, 4), zeros(size + 2, rows.shape[1]), np.zeros(4, np.int64))
    stack[0][0, 2] = len(roots) - 1
    aux = (
        np.zeros(8, np.uint64),
        np.zeros((count, 8), np.uint64),
        np.zeros((9, 8), np.uint64),
        zeros(24, max(count * 4, 1024)),
    )
    init_edges(cols, aux[1])
    return live, aux, stack
