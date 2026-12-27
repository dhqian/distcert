"""Packings of odd checks with weights one and one half, and related choices for the proof search.

combine chooses odd checks for a packing closure. It drops the checks with the most overlaps, and if too few checks
remain it combines checks of weight one with checks of weight one half, which may share free qubits in pairs; qubits
where the chosen checks still overlap too much are returned for branching. forecast chooses an odd check to branch on
by an estimate of the cost of its children, and repeat_order sorts qubits by decreasing degree and then by the number
of 4-cycles of the Tanner graph through them, fewest first.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import bit, popcount, ctz


@njit(cache=True, no_cfunc_wrapper=True)
def repeat_order(rows, cols, order):
    repeats = np.zeros(len(cols), np.int32)
    seen = np.zeros(len(cols), np.int32)
    for col in range(len(cols)):
        for idx in range(1, cols[col, 0] + 1):
            row = cols[col, idx]
            for pos in range(1, rows[row, 0] + 1):
                other = rows[row, pos]
                if other != col:
                    repeats[col] += seen[other]
                    seen[other] += 1
        for idx in range(1, cols[col, 0] + 1):
            row = cols[col, idx]
            for pos in range(1, rows[row, 0] + 1):
                seen[rows[row, pos]] = 0
    keys = (repeats.max() + 1) * (-cols[:, 0]) + repeats
    return order[np.argsort(keys[order], kind="mergesort")]


@register_jitable(cache=True, no_cfunc_wrapper=True)
def incidence(active, count, graph, cols, location, masks, hot, rows, joint, taken, heavy):
    edges = 0
    triples = 0
    for idx in range(count):
        graph[idx] = 0
        heavy[idx] = 0
    for idx in range(1, count):
        row = active[idx]
        free = taken[row]
        seen = np.uint32(0)
        repeated = np.uint64(0)
        for prev in range(idx):
            bits = joint[row, active[prev]] & free
            if bits:
                edges += 1
                graph[idx] |= bit(prev)
                graph[prev] |= bit(idx)
                if bits & (bits - 1):
                    heavy[idx] |= bit(prev)
                    heavy[prev] |= bit(idx)
                repeated |= np.uint64(seen & bits)
                seen |= bits
        while repeated:
            col = rows[row, ctz(repeated) + 1]
            repeated &= repeated - np.uint64(1)
            mask = np.uint64(0)
            for pos in range(1, cols[col, 0] + 1):
                slot = location[cols[col, pos]]
                mask |= bit(slot) & (np.uint64(0) - np.uint64(slot >= 0))
            if mask < bit(idx + 1):
                masks[triples] = mask
                hot[triples] = col
                triples += 1
    return edges, triples


@register_jitable(cache=True, no_cfunc_wrapper=True)
def build(active, count, graph, joint, taken, visible):
    edges = 0
    for idx in range(count):
        row = active[idx]
        free = taken[row]
        shared = np.uint32(0)
        repeated = np.uint32(0)
        links = np.uint64(0)
        for prev in range(count):
            mask = joint[row, active[prev]] & free
            links |= np.uint64(mask != 0) << np.uint64(prev)
            repeated |= mask & shared
            shared |= mask
        graph[idx] = links
        visible[idx] = repeated
        edges += popcount(links)
    return edges // 2


@register_jitable(cache=True, no_cfunc_wrapper=True)
def extract(active, rest, visible, rows, cols, location, masks, hot):
    triples = 0
    subset = rest
    while rest:
        idx = np.int64(ctz(rest))
        rest &= rest - np.uint64(1)
        row = active[idx]
        repeated = visible[idx]
        while repeated:
            col = rows[row, ctz(repeated) + 1]
            repeated &= repeated - np.uint64(1)
            mask = np.uint64(0)
            for pos in range(1, cols[col, 0] + 1):
                slot = location[cols[col, pos]]
                mask |= bit(slot) & (np.uint64(0) - np.uint64(slot >= 0))
            if popcount(mask & rest) >= 2 and not (mask & subset & (bit(idx) - np.uint64(1))):
                masks[triples] = mask
                hot[triples] = col
                triples += 1
    return triples


@register_jitable(cache=True, no_cfunc_wrapper=True)
def combine(
    active, count, budget, stored, depth, branch, graph, limit, cols, location, rows, joint, taken, scratch, fast
):
    masks, hot, heavy = scratch
    if fast:
        edges = build(active, count, graph, joint, taken, heavy)
        triples = -1
    else:
        edges, triples = incidence(active, count, graph, cols, location, masks, hot, rows, joint, taken, heavy)
    all_rows = bit(count) - np.uint64(1)
    field = all_rows
    for _ in range(count - budget - 1):
        if not edges:
            break
        worst = 0
        drop = 0
        scan = field
        while scan:
            idx = np.int64(ctz(scan))
            degree = popcount(graph[idx] & field)
            if not fast:
                degree = 8 * degree + 9 * popcount(heavy[idx] & field)
            if degree > worst:
                worst = degree
                drop = idx
            scan &= scan - np.uint64(1)
        field ^= bit(drop)
        edges -= popcount(graph[drop] & field)
    units = field
    halves = np.uint64(0)
    if edges and count >= budget + 2:
        rest = all_rows
        singles = np.uint64(0)
        while rest:
            scan = rest
            while scan:
                idx = np.int64(ctz(scan))
                nearby = graph[idx] & rest
                if popcount(nearby) <= 1:
                    singles |= bit(idx)
                    rest &= ~(nearby | bit(idx))
                    scan &= rest
                else:
                    scan &= scan - np.uint64(1)
            need = 2 * (budget - popcount(singles)) + 1
            if need < 0:
                units = singles
                edges = 0
                break
            spare = popcount(rest) - need
            if spare < 0:
                break
            if triples < 0:
                triples = extract(active, rest, heavy, rows, cols, location, masks, hot)
            best = 0
            worst = 0
            size = 0
            seen = np.uint64(0)
            repeat = np.uint64(0)
            cap = min(limit, edges, 3)
            for item in range(triples):
                mask = masks[item] & rest
                if popcount(mask) >= 3:
                    if size >= cap and not spare:
                        break
                    if size < cap:
                        branch[depth, size] = hot[item]
                    size += 1
                    repeat |= mask & seen
                    seen |= mask
            if spare > 0 and size:
                scan = repeat if repeat else seen
                while scan:
                    slot = np.int64(ctz(scan))
                    degree = popcount(rest & graph[slot])
                    if degree > worst:
                        best = slot
                        worst = degree
                    scan &= scan - np.uint64(1)
                rest ^= bit(best)
                continue
            if size < cap:
                while popcount(rest) > need:
                    rest &= rest - np.uint64(1)
                units = singles
                halves = rest
                edges = size
            break
    used = 0
    size = 0
    while units:
        idx = np.int64(ctz(units))
        units &= units - np.uint64(1)
        row = active[idx]
        stored[depth, used] = row
        used += 1
        if used > budget:
            break
        adjacent = graph[idx] & units
        if adjacent:
            covered = np.uint64(0)
            while adjacent:
                covered |= np.uint64(joint[row, active[ctz(adjacent)]])
                adjacent &= adjacent - np.uint64(1)
            covered &= np.uint64(taken[row])
            while covered:
                col = rows[row, ctz(covered) + 1]
                covered &= covered - np.uint64(1)
                for prev in range(size):
                    if branch[depth, prev] == col:
                        break
                else:
                    if size == limit:
                        return -1, 0
                    branch[depth, size] = col
                    size += 1
    if not halves:
        return size, 0
    extra = popcount(halves)
    while halves:
        stored[depth, used] = active[ctz(halves)]
        used += 1
        halves &= halves - np.uint64(1)
    return edges, extra


@register_jitable(cache=True, no_cfunc_wrapper=True)
def forecast(active, count, cols, location, rows, joint, taken, model):
    winner = -1
    best = 1.0e100
    scale = (model % 10) * 0.021
    hit = (model // 10 % 10 - 4) * 0.18
    for idx in range(count):
        row = active[idx]
        price = 0.0
        for pos in range(1, rows[row, 0] + 1):
            col = rows[row, pos]
            if not taken[row] & (1 << (pos - 1)):
                continue
            weight = cols[col, 0]
            incidence_count = 0
            contact = 0
            for offset in range(1, weight + 1):
                other = cols[col, offset]
                present = location[other] >= 0
                incidence_count += present
                free = taken[other]
                links = 0
                for prev in range(count):
                    links += popcount(np.uint64(joint[other, active[prev]] & free))
                contact += -links if present else links
            contact -= (weight + 1 - 2 * incidence_count) * incidence_count
            value = hit * (incidence_count - 1) + scale * contact - 0.55 * (weight - 5)
            price += 2.0**value
            if price >= best:
                break
        if price < best:
            best = price
            winner = row
    return winner
