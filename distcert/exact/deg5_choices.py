"""Node choices for deg5_search, for codes in which two checks share at most one qubit.

The odd checks of a node and their overlaps on free qubits form a graph stored as bit masks; as two overlapping checks
share exactly one qubit, every edge stands for one qubit (edge_table). needle chooses between closing the node by a
packing or fractional packing of odd checks, branching on a chain of qubits (edges left among the chosen checks) before
such a packing, and branching on an odd check. retain derives the graph of a child from that of its parent with the
BMI2 instruction pext, when the processor has it.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit, types
from numba.extending import intrinsic
from llvmlite import binding, ir
from .binary import low, pop


@intrinsic
def compress(typingctx, value, mask):
    def gen(context, builder, signature, arguments):
        word = ir.IntType(64)
        name = "llvm.x86.bmi.pext.64"
        operation = builder.module.globals.get(name)
        if operation is None:
            operation = ir.Function(builder.module, ir.FunctionType(word, [word, word]), name=name)
        return builder.call(operation, arguments)

    return types.int64(types.int64, types.int64), gen


BMI = binding.get_host_cpu_features().get("bmi2", False)


@njit(inline="always")
def retain(graph, parent, kept, count):
    if not BMI or count > 61:
        return 0
    removed = ((1 << count) - 1) ^ kept
    # Two checks share at most one qubit, so the qubit just added is the only one joining two of the removed checks.
    # Later siblings exclude that qubit, so these edges are cleared in the parent's graph too; this child drops
    # their endpoints.
    if removed & (removed - 1):
        todo = removed
        while todo:
            parent[low(todo)] &= ~removed
            todo &= todo - 1
    total = 0
    while kept:
        graph[total] = compress(parent[low(kept)], ~removed)
        kept &= kept - 1
        total += 1
    return total


@njit(cache=True, no_cfunc_wrapper=True)
def edge_table(columns, checks, lanes):
    size = len(checks)
    tags = np.zeros((size, size), np.int32)
    for col in range(len(columns)):
        for pos in range(1, columns[col, 0] + 1):
            for slot in range(1, pos):
                src = columns[col, pos]
                dest = columns[col, slot]
                assert not tags[src, dest]
                tags[src, dest] = tags[dest, src] = col + 1
    for col in range(len(columns)):
        for pos in range(1, columns[col, 0] + 1):
            row = columns[col, pos]
            lanes[col, row] = 1 << (6 * (pos - 1))
    return tags


@njit(inline="always")
def value(odd, count, graph, col, hit, lanes, rates, settings):
    removed = 0
    hits = hit
    while hits:
        removed |= lanes[col, odd[low(hits)]]
        hits &= hits - 1
    bonus = 0
    new = 0
    for idx in range(count):
        old = graph[idx]
        bonus -= rates[pop(old)]
        if not ((hit >> idx) & 1):
            extra = lanes[col, odd[idx]] & ~removed
            new += extra
            bonus += rates[pop(old & ~hit) + pop(extra)]
    for slot in range(5):
        bonus += rates[(new >> (6 * slot)) & 63]
    return np.exp2((settings[0] * (pop(hit) - 2) + settings[1] * bonus * 0.01) * 0.01)


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def patch_half(odd, graph, available, budget, tags, touched, losses, chain, ceiling):
    whole = 0
    while pop(available) > budget:
        todo = available
        while todo:
            idx = low(todo)
            near = graph[idx] & available
            if near & (near - 1):
                todo &= todo - 1
            else:
                available ^= near | (1 << idx)
                whole |= 1 << idx
                budget -= 1
                if budget < 0:
                    return 0, whole, 0
                todo = available
        excess = pop(available) - 2 * budget - 1
        if excess < 0:
            break
        todo = available
        best = -1.0
        which = 0
        length = 0
        while todo:
            idx = low(todo)
            todo &= todo - 1
            neighbors = graph[idx] & todo
            if excess:
                losses[idx] = pop(graph[idx] & available)
            while neighbors:
                dest = low(neighbors)
                neighbors &= neighbors - 1
                both = neighbors & graph[dest]
                if both:
                    col = tags[odd[idx], odd[dest]] - 1
                    while both:
                        third = low(both)
                        both &= both - 1
                        if touched[col, odd[third]]:
                            if not excess:
                                duplicate = False
                                for earlier in range(length):
                                    if chain[earlier] == col:
                                        duplicate = True
                                        break
                                if duplicate:
                                    break
                                if length + 1 >= ceiling:
                                    return -1, 0, 0
                                chain[length] = col
                                length += 1
                            else:
                                losses[idx] += 100
                                for node in (dest, third):
                                    amount = pop(graph[node] & available) + 100
                                    if amount > best:
                                        best, which = amount, node
                            break
            if excess and losses[idx] > best:
                best, which = losses[idx], idx
        if not excess:
            return length, whole, available
        available ^= 1 << which
    return -1, 0, 0


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def needle(odd, count, budget, free, sorted_rows, joint, graph, chain, aux, settings, depth, pricing, prefix):
    touched, overlap, tags, memo, codes, incidence, losses, weights, lanes, rates, heads = pricing
    pivot = 0
    available = (1 << count) - 1
    for idx in range(prefix):
        if not free[odd[idx]]:
            return -1, odd[idx], 0
    for idx in range(prefix, count):
        row = odd[idx]
        mask = free[row]
        if not mask:
            return -1, row, 0
        data = 0
        prev = 0
        while prev + 4 <= idx:
            block = np.int64((joint[row, odd[prev]] & mask) != 0)
            block |= np.int64((joint[row, odd[prev + 1]] & mask) != 0) << 1
            block |= np.int64((joint[row, odd[prev + 2]] & mask) != 0) << 2
            block |= np.int64((joint[row, odd[prev + 3]] & mask) != 0) << 3
            data |= block << prev
            prev += 4
        while prev < idx:
            data |= np.int64((joint[row, odd[prev]] & mask) != 0) << prev
            prev += 1
        todo = data
        while todo:
            graph[low(todo)] |= 1 << idx
            todo &= todo - 1
        graph[idx] = data
    if count <= budget:
        top = 1e80
        for idx in range(count):
            row = odd[idx]
            bits = free[row]
            cost = 0.0
            while bits:
                col = sorted_rows[row, low(bits)]
                bits &= bits - 1
                hit = 1 << idx
                others = graph[idx]
                while others:
                    pos = low(others)
                    hit |= np.int64(touched[col, odd[pos]] != 0) << pos
                    others &= others - 1
                cost += value(odd, count, graph, col, hit, lanes, rates, settings)
                if cost >= top:
                    break
            if cost < top:
                top, pivot = cost, row
        return -1, pivot, 0
    subset = available
    for step in range(count - budget - 1):
        high = -1
        which = 0
        todo = subset
        while todo:
            idx = low(todo)
            degree = pop(graph[idx] & subset)
            if degree > high:
                high, which = degree, idx
            todo &= todo - 1
        subset ^= 1 << which
        if high == 0:
            while pop(subset) > budget + 1:
                subset &= subset - 1
            return 0, subset, 0
    todo = subset
    edge_count = 0
    while todo:
        idx = low(todo)
        todo &= todo - 1
        edge_count += pop(graph[idx] & todo)
    if not edge_count:
        return 0, subset, 0
    used, fixed, halves = patch_half(odd, graph, available, budget, tags, touched, losses, chain, edge_count)
    if used == 0:
        return 0, fixed, halves
    if not halves or used >= edge_count:
        used = 0
        halves = 0
        todo = subset
        while todo:
            idx = low(todo)
            todo &= todo - 1
            neighbors = graph[idx] & todo
            while neighbors:
                col = tags[odd[idx], odd[low(neighbors)]] - 1
                neighbors &= neighbors - 1
                if not incidence[col]:
                    incidence[col] = 1
                    chain[used] = col
                    used += 1
        for pos in range(used):
            incidence[chain[pos]] = 0
    else:
        subset = fixed
    if used < settings[3] or depth > settings[2] or count <= budget + 1:
        return used, subset, halves
    total = 0
    for idx in range(count):
        neighbors = graph[idx] & ((1 << idx) - 1)
        while neighbors:
            pos = low(neighbors)
            neighbors &= neighbors - 1
            col = tags[odd[idx], odd[pos]] - 1
            if not incidence[col]:
                codes[total] = col
                total += 1
            incidence[col] |= (1 << idx) | (1 << pos)
    for idx in range(count):
        losses[idx] = 0.0
        heads[idx] = pop(graph[idx])
    for pos in range(total):
        col = codes[pos]
        mask = incidence[col]
        if depth >= settings[4]:
            change = 0
            for idx in range(count):
                change += overlap[col, odd[idx]]
            hits = pop(mask)
            change -= hits * (5 - hits)
            temp = mask
            while temp:
                change -= 2 * heads[low(temp)]
                temp &= temp - 1
            price = np.exp2(0.82 * (hits - 2) + 0.095 * change)
        else:
            price = value(odd, count, graph, col, mask, lanes, rates, settings)
        memo[col] = price
        weight = price / (pop(mask) - 1)
        weights[col] = weight
        while mask:
            losses[low(mask)] += weight
            mask &= mask - 1
    chosen = available
    for step in range(count - budget - 1):
        high = -1.0
        which = 0
        todo = chosen
        while todo:
            idx = low(todo)
            if losses[idx] > high:
                high, which = losses[idx], idx
            todo &= todo - 1
        chosen ^= 1 << which
        neighbors = graph[which] & chosen
        while neighbors:
            pos = low(neighbors)
            neighbors &= neighbors - 1
            col = tags[odd[which], odd[pos]] - 1
            if not (incidence[col] & (chosen ^ (1 << pos))):
                losses[pos] -= weights[col]
    candidate = 0.0
    length = 0
    for pos in range(total):
        col = codes[pos]
        mask = incidence[col] & chosen
        if mask & (mask - 1):
            aux[length] = col
            length += 1
            candidate += memo[col]
        incidence[col] = 0
    cost = 0.0
    for idx in range(used):
        cost += memo[chain[idx]]
    if candidate < cost:
        used, subset, halves = length, chosen, 0
        for idx in range(length):
            chain[idx] = aux[idx]
    for pos in range(1, used):
        col = chain[pos]
        idx = pos
        while idx > 0 and memo[chain[idx - 1]] > memo[col]:
            chain[idx] = chain[idx - 1]
            idx -= 1
        chain[idx] = col
    return used, subset, halves
