"""Witness search that polishes light logicals by adding stabilizers.

search orders the qubits by diffusion from seed qubits of one sector and takes the information set of that order.
shortlist keeps the lightest nontrivial vectors among the kernel basis vectors and the sums of two of them, and descend
lowers their weight by adding one or two rows of the other check matrix at a time, allowing a few moves that leave the
weight unchanged. tournament diffuses from up to 32 seeds at once and returns the most evenly spread field.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import popcount, save_support, forward
from .spread import diffuse


@register_jitable(cache=True, no_cfunc_wrapper=True)
def shortlist(state, bound, quota):
    basis, labels, free, pivots = state
    width = basis.shape[1]
    packed = np.ascontiguousarray(basis.T)
    distance = np.empty(len(free), np.int32)
    choices = np.empty((quota, 3), np.int32)
    keys = np.empty(quota, np.uint64)
    used = 0
    worst = bound
    replace = -1
    for row in range(len(free)):
        weight = 1
        for other in range(row):
            distance[other] = 2
        for idx in range(width):
            word = basis[row, idx]
            weight += popcount(word)
            for other in range(row):
                distance[other] += popcount(word ^ packed[idx, other])
        distance[row] = weight
        for other in range(row + 1):
            weight = distance[other]
            if weight >= worst:
                continue
            key = labels[row]
            if other != row:
                key ^= labels[other]
            if not key:
                continue
            slot = used
            for place in range(used):
                if keys[place] == key:
                    slot = place
                    break
            if slot < used and choices[slot, 0] <= weight:
                continue
            if slot == quota:
                slot = replace
            if slot == used:
                used += 1
            choices[slot, 0] = weight
            choices[slot, 1] = row
            choices[slot, 2] = -1 if other == row else other
            keys[slot] = key
            if used == quota:
                replace = 0
                for place in range(1, used):
                    if choices[place, 0] > choices[replace, 0]:
                        replace = place
                worst = choices[replace, 0]
    outputs = np.empty((used, bound + 1), np.int32)
    for slot in range(used):
        outputs[slot, 0] = choices[slot, 0]
        save_support(outputs[slot, 1:], basis, free, pivots, choices[slot, 1], choices[slot, 2])
    return outputs


@register_jitable(cache=True, no_cfunc_wrapper=True)
def descend(rows, cols, support, limit, equal):
    present = np.zeros(len(cols), np.int32)
    gain = -rows[:, 0]
    for col in support:
        present[col] = 1
        for pos in range(1, cols[col, 0] + 1):
            gain[cols[col, pos]] += 2
    extra = np.empty(len(rows), np.int32)
    seen = np.zeros(len(rows), np.int32)
    blocked = np.zeros(len(rows), np.uint8)
    visit = np.empty(len(rows), np.int32)
    weight = len(support)
    for turn in range(256):
        best = 0
        first = second = -1
        lateral = -1
        for row in range(len(rows)):
            if gain[row] > best:
                best, first = gain[row], row
            elif gain[row] == 0 and not blocked[row] and lateral < 0 and rows[row, 0]:
                lateral = row
        if not best:
            for row in range(len(rows)):
                if gain[row] <= -rows[row, 0]:
                    continue
                count = 0
                token = 1 + turn * len(rows) + row
                for idx in range(1, rows[row, 0] + 1):
                    col = rows[row, idx]
                    for pos in range(1, cols[col, 0] + 1):
                        other = cols[col, pos]
                        if other >= row:
                            continue
                        if seen[other] != token:
                            visit[count] = other
                            count += 1
                            seen[other] = token
                            extra[other] = 0
                        extra[other] += 2 - 4 * present[col]
                for idx in range(count):
                    other = visit[idx]
                    value = gain[other] + gain[row] + extra[other]
                    if value > best:
                        best, first, second = value, row, other
        if first < 0:
            if lateral < 0 or weight > limit or not equal:
                break
            first = lateral
            equal -= 1
            blocked[first] = 1
        weight -= best
        for row in (first, second):
            if row >= 0:
                for idx in range(1, rows[row, 0] + 1):
                    col = rows[row, idx]
                    present[col] ^= 1
                    delta = 4 * present[col] - 2
                    for pos in range(1, cols[col, 0] + 1):
                        gain[cols[col, pos]] += delta
    return np.flatnonzero(present).astype(np.int32)


@njit(cache=True, no_cfunc_wrapper=True)
def candidates(state, rows, cols, upper):
    pool = shortlist(state, upper + 14, 4)
    winner = np.empty(0, np.int32)
    for slot in range(len(pool)):
        answer = descend(rows, cols, pool[slot, 1 : 1 + pool[slot, 0]], upper + 3, 8)
        if len(answer) < upper:
            upper = len(answer)
            winner = answer
    return winner


@register_jitable(cache=True, no_cfunc_wrapper=True)
def product(rows, fields, flow):
    for index in range(len(rows)):
        for lane in range(32):
            flow[index, lane] = 0.0
        for pos in range(1, rows[index, 0] + 1):
            col = rows[index, pos]
            for lane in range(32):
                flow[index, lane] += fields[col, lane]
        scale = 1.0 / max(rows[index, 0], 1)
        for lane in range(32):
            flow[index, lane] *= scale


@njit(cache=True, no_cfunc_wrapper=True)
def tournament(rows, cols, seeds):
    fields = np.zeros((len(cols), 32), np.float64)
    flow = np.empty((len(rows), 32), np.float64)
    for index in range(min(len(seeds), 32)):
        fields[seeds[index], index] = 1.0
    for step in range(6):
        product(rows, fields, flow)
        product(cols, flow, fields)
    root = np.zeros(32, np.float64)
    total = np.zeros(32, np.float64)
    for col in range(len(cols)):
        scale = 1.0 / max(cols[col, 0], 1) ** 2
        for lane in range(32):
            value = fields[col, lane] * scale
            fields[col, lane] = value
            root[lane] += np.sqrt(value)
            total[lane] += value
    best = -1.0
    winner = 0
    for lane in range(min(len(seeds), 32)):
        if total[lane] > 0.0:
            value = root[lane] ** 2 / total[lane]
            if value > best:
                winner = lane
                best = value
    return fields[:, winner].copy()


def initialize(run):
    run.polished = 0
    run.focus = []
    run.near_hits = [0, 0]
    run.tried = [0, 0]
    for side in range(2):
        degree = run.degrees[side]
        other = run.degrees[1 - side]
        mode = np.bincount(other.astype(np.int32)).argmax()
        selected = np.flatnonzero((degree < np.median(degree)) & (other == mode))
        run.focus.append(selected if len(selected) else np.arange(run.size))


def search(run, deadline, first=False):
    select = all(item.singletons for item in run.proofs) and run.upper**2 < run.size * 1.6
    initial = run.upper
    while run.ctx.elapsed() < deadline:
        side = run.polished % 2
        if run.polished >= 6 and run.polished % 4 >= 2:
            left = (1 + run.near_hits[0]) * (8 + run.tried[1])
            right = (1 + run.near_hits[1]) * (8 + run.tried[0])
            if left != right:
                side = int(left < right)
        run.polished += 1
        run.tried[side] += 1
        source = run.focus[side]
        if select and run.polished <= 8:
            seeds = run.rng.choice(source, size=min(32, len(source)), replace=False)
            field = tournament(*run.adj[side], seeds)
            if not field.any():
                field = diffuse(*run.adj[side], seeds[:1], 5, 2)
        elif run.tried[side] % 5:
            seeds = source[run.rng.integers(len(source), size=1)]
            field = diffuse(*run.adj[side], seeds, 5 + run.tried[side] % 2, 2)
        else:
            seeds = run.rng.integers(run.size, size=1)
            field = diffuse(*run.adj[side], seeds, 5 + run.tried[side] % 2, 2)
        order = np.argsort(-field * (1.0 + 0.15 * run.rng.random(run.size))).astype(np.int32)
        state = forward(run.adj[side][0], run.fac[1 - side][3], order)
        answer = candidates(state, *run.adj[1 - side], int(run.upper) + 1)
        if len(answer):
            run.near_hits[side] += 1
            if len(answer) < run.upper:
                run.submit(side, answer)
        if first and (run.upper < initial - 1 or run.polished >= 8):
            break
