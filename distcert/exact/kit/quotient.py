"""Odd-weight vectors of ker H built from paths in the check graph, used as class terms by triangle.py.

pair_edges links two checks by a pair of qubits of a common check whose columns add up to the unit vectors of the two
checks; a pair whose columns add up to a single unit vector links that check to an extra boundary node. generate joins
a qubit to the boundary node by cheapest paths from each of its checks, computed modulo a three-fold symmetry of the
code, with prices that rise with use so that the samples differ; improve then adds checks while that lowers the price.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit


@njit(cache=True, no_cfunc_wrapper=True)
def pair_edges(rows, cols):
    count = len(rows)
    edges = np.full((count + 1, 1 + rows.shape[1] ** 2, 3), -1, np.int32)
    sizes = np.zeros(count + 1, np.int32)
    boundary = []
    for row in range(count):
        for pos, left in enumerate(rows[row]):
            if left < 0:
                break
            for right in rows[row, :pos]:
                src = -1
                dst = -1
                common = 0
                for check in cols[left]:
                    if check < 0:
                        break
                    if check not in cols[right]:
                        if src != -1:
                            src = -2
                            break
                        src = check
                    elif check < row:
                        common = 1
                if src == -2 or common:
                    continue
                for check in cols[right]:
                    if check < 0:
                        break
                    if check not in cols[left]:
                        if dst != -1:
                            dst = -2
                            break
                        dst = check
                if dst == -2 or (src == -1 and dst == -1):
                    continue
                if src == -1 or dst == -1:
                    boundary.append((np.int32(max(src, dst)), left, right))
                else:
                    if sizes[src] < edges.shape[1]:
                        edges[src, sizes[src]] = np.int32(dst), left, right
                        sizes[src] += 1
                    if sizes[dst] < edges.shape[1]:
                        edges[dst, sizes[dst]] = np.int32(src), left, right
                        sizes[dst] += 1
    pointers = np.zeros(count + 2, np.int32)
    for row in range(count):
        pointers[row + 1] = pointers[row] + sizes[row]
    pointers[count + 1] = pointers[count] + len(boundary)
    flat = np.zeros((pointers[-1], 3), np.int32)
    for row in range(count):
        for pos in range(sizes[row]):
            flat[pointers[row] + pos] = edges[row, pos]
    for pos, edge in enumerate(boundary):
        flat[pointers[count] + pos] = edge
    return pointers, flat


@register_jitable(cache=True, no_cfunc_wrapper=True)
def improve(rows, cols, mask, price):
    for _ in range(128):
        saving = 1e-8
        winner = -1
        for bit in range(len(mask)):
            if not mask[bit]:
                continue
            for row in cols[bit]:
                if row < 0:
                    break
                delta = 0.0
                for other in rows[row]:
                    if other < 0:
                        break
                    delta += price[other] if mask[other] else -price[other]
                if delta > saving:
                    saving = delta
                    winner = row
        if winner < 0:
            return
        for other in rows[winner]:
            if other < 0:
                break
            mask[other] ^= 1


@njit(cache=True, no_cfunc_wrapper=True)
def sparse(matrix):
    if len(matrix) == 0:
        return np.empty((0, 0), np.int32), np.empty((matrix.shape[1], 0), np.int32)
    row_weight = np.zeros(matrix.shape[0], np.int32)
    col_weight = np.zeros(matrix.shape[1], np.int32)
    for row in range(len(matrix)):
        for bit in range(matrix.shape[1]):
            if matrix[row, bit]:
                row_weight[row] += 1
                col_weight[bit] += 1
    rows = np.full((len(row_weight), row_weight.max()), -1, np.int32)
    cols = np.full((len(col_weight), col_weight.max()), -1, np.int32)
    row_weight[:] = 0
    col_weight[:] = 0
    for row in range(len(matrix)):
        for bit in range(matrix.shape[1]):
            if matrix[row, bit]:
                rows[row, row_weight[row]] = bit
                cols[bit, col_weight[bit]] = row
                row_weight[row] += 1
                col_weight[bit] += 1
    return rows, cols


@njit(cache=True, no_cfunc_wrapper=True)
def generate(rows, cols, ptr, edges, images, cycles, amount, rate, counts):
    boundary = len(rows)
    shift = np.empty(boundary, np.int32)
    reps = np.empty(boundary, np.int32)
    for row in range(boundary):
        rotation = 0
        for step in (1, 2):
            if cycles[step, row] < cycles[rotation, row]:
                rotation = step
        shift[row] = rotation
        reps[row] = cycles[rotation, row]
    roots = np.flatnonzero((images[0] <= images[1]) & (images[0] <= images[2]))
    distance = np.empty(boundary + 1)
    pred = np.empty((boundary, 4), np.int32)
    queue = np.empty(boundary + 2, np.int32)
    queued = np.zeros(boundary + 1, np.uint8)
    price = np.empty(len(cols))
    lookup = np.exp(-np.minimum(24.0, np.arange(257) * rate))
    pool = np.zeros((amount, len(cols)), np.uint8)
    for index in range(amount):
        top = counts.max()
        for bit in range(len(cols)):
            price[bit] = lookup[min(256, top - counts[bit])]
        distance.fill(1.0e30)
        distance[boundary] = 0.0
        queue[0] = boundary
        begin = 0
        end = 1
        while begin != end:
            row = queue[begin]
            queued[row] = 0
            begin += 1
            if begin == len(queue):
                begin = 0
            for offset in range(ptr[row], ptr[row + 1]):
                other = edges[offset, 0]
                point = edges[offset, 1]
                second = edges[offset, 2]
                dest = reps[other]
                value = distance[row] + price[point] + price[second]
                if value < distance[dest]:
                    distance[dest] = value
                    pred[dest, 0] = row
                    pred[dest, 1] = point
                    pred[dest, 2] = second
                    pred[dest, 3] = shift[other]
                    if not queued[dest]:
                        queued[dest] = 1
                        queue[end] = dest
                        end += 1
                        if end == len(queue):
                            end = 0
        best = 1.0e29
        leader = -1
        for bit in roots:
            value = price[bit]
            for row in cols[bit]:
                if row < 0:
                    break
                value += distance[reps[row]]
            if value < best:
                leader = bit
                best = value
        if leader < 0:
            return pool[:0]
        mask = pool[index]
        mask[leader] = 1
        for row in cols[leader]:
            if row < 0:
                break
            current = reps[row]
            phase = 3 - shift[row]
            while current != boundary:
                phase = (phase + pred[current, 3]) % 3
                mask[images[phase, pred[current, 1]]] ^= 1
                mask[images[phase, pred[current, 2]]] ^= 1
                current = pred[current, 0]
        improve(rows, cols, mask, price)
        for bit in range(len(mask)):
            if mask[bit]:
                for phase in range(3):
                    counts[images[phase, bit]] += 1
    return pool


def warmup(rows, cols, ptr, edges):
    images = np.tile(np.arange(len(cols)), (3, 1))
    cycles = np.tile(np.arange(len(rows)), (3, 1))
    generate(rows, cols, ptr, edges, images, cycles, 1, 0.3, np.zeros(len(cols), np.int32))
