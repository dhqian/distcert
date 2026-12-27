"""Colour refinement on the Tanner graph, and greedy qubit orders built from symmetry orbits.

unique_rows and starts detect codes whose qubits are all told apart by colour refinement and which therefore have no
nontrivial symmetry; starts then also returns one qubit order for each check matrix. plans builds qubit orders for the
proof search that place whole orbits one after another, starting from given orbits and preferring orbits whose qubits
lie in checks with few qubits left to place.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .action import cycle_colors


@register_jitable(cache=True, no_cfunc_wrapper=True)
def scramble(values):
    left = (values ^ (values >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    right = (left ^ (left >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return right ^ (right >> np.uint64(31))


@njit(cache=True, no_cfunc_wrapper=True)
def pass_one(rows, colors, output):
    for row in range(len(rows)):
        value = np.uint64(0)
        for pos in range(1, rows[row, 0] + 1):
            value += colors[rows[row, pos]]
        output[row] = scramble(value + np.uint64(13) * output[row])


@njit(cache=True, no_cfunc_wrapper=True)
def unique_rows(rows, cols, other, reverse):
    colors = np.full(len(cols), 1, np.uint64)
    check = np.full(len(rows), 2, np.uint64)
    stabilizer = np.full(len(other), 2, np.uint64)
    target = np.empty_like(colors)
    for step in range(4):
        pass_one(rows, colors, check)
        pass_one(other, colors, stabilizer)
        target[:] = colors
        pass_one(cols, check, target)
        pass_one(reverse, stabilizer, colors)
        colors += target
        if step:
            sorted_values = np.sort(colors)
            if np.all(sorted_values[1:] != sorted_values[:-1]):
                return True
    return False


def starts(adj):
    scores = [cycle_colors(rows, cols) for rows, cols in adj]
    if np.array_equal(np.sort(scores[0]), np.sort(scores[1])):
        return None
    size = len(adj[0][1])
    colors = np.zeros(size, np.uint64)
    for (_, cols), score in zip(adj, scores):
        value = np.zeros_like(colors)
        pass_one(cols, score.astype(np.uint64), value)
        colors += value
    for _ in range(2):
        combined = np.zeros_like(colors)
        for rows, cols in adj:
            values = np.zeros(len(rows), np.uint64)
            target = colors.copy()
            pass_one(rows, colors, values)
            pass_one(cols, values, target)
            combined += target
        colors = combined
        if len(np.unique(colors)) == size:
            orders = []
            for (_, cols), score in zip(adj, scores):
                local = score[cols[:, 1:]]
                key = local.std(1) + 0.5 * local.mean(1)
                orders.append(np.argsort(key))
            return orders
    return None


@njit(cache=True, no_cfunc_wrapper=True)
def plans(rows, cols, roots, orbit, starts):
    count = len(roots)
    codes = np.zeros(len(rows), np.uint64)
    for rid in range(len(rows)):
        key = np.uint64(1)
        temp = np.empty(rows[rid, 0], np.int32)
        for loc in range(len(temp)):
            group = orbit[rows[rid, loc + 1]]
            ptr = loc
            while ptr and temp[ptr - 1] > group:
                temp[ptr] = temp[ptr - 1]
                ptr -= 1
            temp[ptr] = group
        for pos in range(len(temp)):
            key = key * np.uint64(count) + np.uint64(temp[pos])
        codes[rid] = key
    order = np.argsort(codes)
    freq = np.zeros(len(rows), np.int32)
    links = np.zeros((len(rows), count), np.int32)
    degree = np.zeros(len(rows), np.int32)
    total = 0
    for idx in range(len(order)):
        rid = order[idx]
        if idx == 0 or codes[rid] != codes[order[idx - 1]]:
            degree[total] = rows[rid, 0]
            for pos in range(1, rows[rid, 0] + 1):
                links[total, orbit[rows[rid, pos]]] += 1
            total += 1
        freq[total - 1] += 1
    weights = np.empty((total, count))
    mass = np.bincount(orbit)
    for idx in range(total):
        for group in range(count):
            weights[idx, group] = links[idx, group] * freq[idx] / mass[group]
    price = np.zeros(count)
    for group in range(count):
        price[group] = -0.12 * cols[roots[group], 0]
    result = np.empty((len(starts), len(cols)), np.int32)
    dest = np.empty(count, np.int32)
    for trial in range(len(starts)):
        left = degree[:total].copy()
        marked = price.copy()
        cursor = 0
        for step in range(count):
            score = marked.copy()
            for idx in range(total):
                if left[idx]:
                    factor = 1.0 / left[idx]
                    for group in range(count):
                        score[group] += weights[idx, group] * factor
            pick = starts[trial] if step == 0 else np.argmax(score)
            marked[pick] = -1e20
            dest[pick] = cursor
            cursor += mass[pick]
            for idx in range(total):
                left[idx] -= links[idx, pick]
        for col in range(len(cols)):
            group = orbit[col]
            result[trial, dest[group]] = col
            dest[group] += 1
    return result
