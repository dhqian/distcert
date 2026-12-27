"""Logical string operators for classproof. pair_edges() builds a graph on the checks and a boundary vertex
whose edges are pairs of qubits in a common check that together flip exactly two checks (or one check and the
boundary). sample() draws strings as cheapest paths from a qubit's checks to the boundary, under prices that favour
qubits used by few earlier strings, and improve() lowers their price by adding rows of H."""

import numpy as np
from numba import njit


@njit(cache=True)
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


@njit(cache=True)
def price_string(cols, pointer, edges, price, distance, preds, mask):
    end = len(distance) - 1
    distance[:] = 1e30
    distance[end] = 0.0
    slots = len(distance) + 1
    queued = np.zeros(end + 1, np.uint8)
    queue = np.empty(slots, np.int32)
    queue[0] = end
    begin = 0
    stop = 1
    while begin != stop:
        row = queue[begin]
        queued[row] = 0
        cost = distance[row]
        begin += 1
        if begin == slots:
            begin = 0
        for idx in range(pointer[row], pointer[row + 1]):
            adj, left, right = edges[idx]
            new = cost + price[left] + price[right]
            if new < distance[adj]:
                distance[adj] = new
                preds[adj] = np.int32(row), left, right
                if not queued[adj]:
                    queued[adj] = 1
                    queue[stop] = adj
                    stop += 1
                    if stop == slots:
                        stop = 0
    best_cost = 1e29
    best_bit = -1
    for bit in range(len(cols)):
        cost = price[bit]
        for row in cols[bit]:
            if row < 0:
                break
            cost += distance[row]
        if cost < best_cost:
            best_cost = cost
            best_bit = bit
    if best_bit < 0:
        return False
    mask[:] = 0
    mask[best_bit] = 1
    for start in cols[best_bit]:
        if start < 0:
            break
        current = start
        while current != end:
            prev, left, right = preds[current]
            mask[left] ^= 1
            mask[right] ^= 1
            current = prev
    return True


@njit(cache=True)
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


@njit(cache=True)
def sample(rows, cols, pointer, edges, num, step, counts, shift, flips):
    distance = np.empty(len(rows) + 1)
    preds = np.empty((len(rows), 3), np.int32)
    masks = np.zeros((num, len(cols)), np.uint8)
    price = np.empty(len(cols))
    prices = np.empty(257)
    for delta in range(len(prices)):
        prices[delta] = np.exp(max(-24.0, -delta * step)) + shift
    for idx in range(num):
        lo = np.max(counts)
        for bit in range(len(cols)):
            price[bit] = prices[min(256, int(lo - counts[bit]))]
        if not price_string(cols, pointer, edges, price, distance, preds, masks[idx]):
            return masks[:0]
        if flips:
            improve(rows, cols, masks[idx], price)
        counts += masks[idx]
    return masks


@njit(cache=True)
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
