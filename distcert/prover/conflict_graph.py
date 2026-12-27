"""Conflict graph of the odd checks at a node of vertex_search, used to find packing closures. build() forms the graph
on at most 64 odd checks as 64-bit masks (two checks conflict when their free qubits intersect); independent() looks
for more than `budget` pairwise disjoint checks (a CLOSE_PACK) and halves() for a fractional packing with weights 2
and 1 and D = 2 (a CLOSE_LP). The module also provides the popcount intrinsic population()."""

import numpy as np
from numba import njit, types
from numba.extending import intrinsic

from ..common.bitops import trailing_zeros as first


@intrinsic
def population(typingctx, value):
    if value != types.uint64:
        return None

    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])

    return types.int64(types.uint64), codegen


ONE = np.uint64(1)
ZERO = np.uint64(0)


def buffers(length):
    return (
        np.zeros(length, np.uint64),
        np.empty(64, np.uint64),
        np.empty(64, np.int32),
        np.empty(length + 1, np.uint64),
        np.empty(length + 1, np.int32),
    )


@njit(cache=True)
def build(active, odd, free, local, work):
    masks, ids, bits, other, remote = local
    cover, graph, checks, cliques, touched = work
    remaining = active
    size = 0
    while remaining:
        size += population(odd[first(remaining)] & np.uint64(65535))
        remaining &= remaining - ONE
    if size > 64:
        return ZERO
    count = 0
    used = 0
    cover.fill(ZERO)
    while active:
        vertex = first(active)
        active &= active - ONE
        choices = odd[vertex] & np.uint64(65535)
        while choices:
            row = first(choices)
            choices &= choices - ONE
            part = masks[vertex, row] & free[vertex]
            flag = ONE << np.uint64(count)
            checks[count] = ids[vertex, row]
            adj = ZERO
            while part:
                pos = first(part)
                part &= part - ONE
                bit = bits[vertex, pos]
                previous = cover[bit]
                adj |= previous
                touched[used] = bit
                used += int(population(previous) == 2)
                cover[bit] = previous | flag
            graph[count] = adj | flag
            count += 1
            while adj:
                graph[first(adj)] |= flag
                adj &= adj - ONE
    for index in range(used):
        cliques[index] = cover[touched[index]]
    cliques[used] = ZERO
    return (np.uint64(2) << np.uint64(count - 1)) - ONE


@njit(cache=True)
def independent(rows, graph, budget):
    selected = ZERO
    while population(rows) + population(selected) > budget:
        best = first(rows)
        degree = population(graph[best] & rows)
        remaining = rows & (rows - ONE)
        while degree > 2 and remaining:
            index = first(remaining)
            remaining &= remaining - ONE
            width = population(graph[index] & rows)
            if width < degree:
                degree = width
                best = index
        selected |= ONE << np.uint64(best)
        if population(selected) > budget:
            return selected
        rows &= ~graph[best]
    return ZERO


@njit(cache=True)
def halves(rows, graph, cliques, budget, mode):
    full = ZERO
    scan = rows
    index = 0
    while rows:
        while scan:
            row = first(scan)
            scan &= scan - ONE
            adj = graph[row] & rows
            if population(adj) <= 2:
                full |= ONE << np.uint64(row)
                rows ^= adj
                scan &= rows
        if population(full) > budget:
            return full, ZERO
        if population(rows) + 2 * population(full) <= 2 * budget:
            return ZERO, ZERO
        while cliques[index] and population(cliques[index] & rows) <= 2:
            index += 1
        if not cliques[index]:
            return full, rows
        choose = cliques[index] & rows
        if mode & 256:
            test = choose
            while test:
                key = first(test)
                test &= test - ONE
                if not graph[key] & (rows ^ choose):
                    full |= ONE << np.uint64(key)
                    rows ^= choose
                    scan = rows
                    choose = ZERO
                    if population(full) > budget:
                        return full, ZERO
                    break
            if not choose:
                continue
        best = first(choose)
        degree = population(graph[best] & rows)
        while choose:
            row = first(choose)
            choose &= choose - ONE
            width = population(graph[row] & rows)
            if width > degree:
                best, degree = row, width
        rows ^= ONE << np.uint64(best)
        scan = rows & graph[best]
    return ZERO, ZERO


@njit(cache=True)
def augment(budget, mode, active, odd, free, local, work, selected, mult):
    rows = build(active, odd, free, local, work)
    if not rows:
        return 0, 0
    choice = half = ZERO
    if mode & 64:
        choice = independent(rows, work[1], budget)
    if not choice and mode & 128:
        choice, half = halves(rows, work[1], work[3], budget, mode)
    count = 0
    while choice:
        selected[count] = work[2][first(choice)]
        mult[count] = 2
        count += 1
        choice &= choice - ONE
    if not half:
        return count, 0
    while half:
        selected[count] = work[2][first(half)]
        mult[count] = 1
        count += 1
        half &= half - ONE
    return count, 2
