"""Packing closures of the copies search.

analyze tries to close a node by CLOSE_PACK (disjoint odd checks, found greedily or by compact_pack) or by CLOSE_LP
with integer weights found by fractional, which lowers the weights of the odd checks at overloaded free qubits.
If the node stays open, fractional may propose a qubit to branch on; otherwise analyze picks the odd check whose
free qubits are cheapest under costs.
"""

from numba.extending import register_jitable
from numba import njit
import numpy as np
from .search import popcount as weight64


@njit(cache=True, inline="always")
def put(buffer, pos, value):
    while value >= 128:
        buffer[pos] = 128 | (value & 127)
        pos += 1
        value >>= 7
    buffer[pos] = value
    return pos + 1


@register_jitable(cache=True, no_cfunc_wrapper=True)
def write_lp(odd, size, weights, cap, budget, buffer, pos):
    count = 0
    total = 0
    for index in range(size):
        weight = weights[index]
        if weight > 0:
            count += 1
            total += weight
        if total > cap * budget:
            break
    if total <= cap * budget:
        return -1
    buffer[pos] = 0x21
    pos = put(buffer, pos + 1, cap)
    pos = put(buffer, pos, count)
    for index in range(size):
        weight = weights[index]
        if weight > 0:
            pos = put(buffer, pos, odd[index])
            pos = put(buffer, pos, weight)
            count -= 1
            if not count:
                break
    return pos


@register_jitable(cache=True, no_cfunc_wrapper=True)
def compact_pack(odd, size, budget, work, nhot, buffer, pos):
    loads, incident, hot, weights, penalty, choices, packed, tails, conflicts, policy = work
    one = np.uint64(1)
    for index in range(size):
        conflicts[index] = one << np.uint64(index)
    for edge in range(nhot):
        qubit = hot[edge]
        mask = np.uint64(0)
        for index in range(loads[qubit]):
            mask |= one << np.uint64(incident[qubit, index])
        for index in range(loads[qubit]):
            conflicts[incident[qubit, index]] |= mask
    active = (one << np.uint64(size)) - one
    for count in range(budget + 1):
        if weight64(active) + count <= budget:
            return -1
        best = size + 1
        chosen = 0
        for index in range(size):
            if active & (one << np.uint64(index)):
                degree = int(weight64(conflicts[index] & active))
                if degree < best:
                    best = degree
                    chosen = index
                    if best <= 1:
                        break
        choices[count] = odd[chosen]
        active &= ~conflicts[chosen]
    buffer[pos] = 0x20
    pos = put(buffer, pos + 1, budget + 1)
    for index in range(budget + 1):
        pos = put(buffer, pos, choices[index])
    return pos


@register_jitable(cache=True, no_cfunc_wrapper=True)
def fractional(odd, size, budget, work, nhot, buffer, pos, rounds):
    loads, incident, hot, weights, penalty, choices, packed, tails, conflicts, policy = work
    cap = 120 if rounds < 0 else 1680
    base = min(cap, (cap * budget + cap // 2) // size + 1)
    weights[:size] = base
    target = budget * cap
    eager = rounds < 0 or incident.shape[1] < 7
    degree_limit = incident.shape[1]
    active = 0
    cursor = 0
    total = 0
    for iteration in range(abs(rounds)):
        if iteration:
            deficit = target - total
            if iteration == 1 and deficit > 4 * cap:
                return -1
            increment = 1 + (deficit + (cap // 3 if iteration < 4 else cap // 8)) // size
            for index in range(size):
                weights[index] = min(cap, weights[index] + increment)
            base = min(cap, base + increment)
        cutoff = max(1, cap // base)
        if eager and cutoff < degree_limit:
            for edge in range(active, nhot):
                qubit = hot[edge]
                degree = loads[qubit]
                if degree > cutoff:
                    hot[edge] = hot[active]
                    hot[active] = qubit
                    for which in range(degree):
                        packed[cursor] = incident[qubit, which]
                        cursor += 1
                    tails[active] = cursor
                    penalty[active] = 0
                    active += 1
            degree_limit = cutoff
        start = 0
        restored = False
        for edge in range(active):
            end = tails[edge]
            degree = end - start
            overload = -cap
            for which in range(start, end):
                overload += weights[packed[which]]
            if overload > 0 or (penalty[edge] and overload < 0):
                change = max(-penalty[edge], (overload + degree - 1) // degree)
                if change < 0:
                    restored = True
                penalty[edge] += change
                for which in range(start, end):
                    index = packed[which]
                    weight = weights[index] - change
                    if weight < 0:
                        restored = True
                    weights[index] = min(base, max(0, weight))
            start = end
        total = 0
        for index in range(size):
            total += weights[index]
        if total > target:
            # Activate only the qubits whose constraint is violated. Swapping a qubit into the active prefix of hot
            # leaves the unexamined rest of the list intact, and every update in this scan decreases weights.
            for edge in range(active, active if eager else nhot):
                qubit = hot[edge]
                degree = loads[qubit]
                if degree <= cutoff:
                    continue
                overload = -cap
                for which in range(degree):
                    overload += weights[incident[qubit, which]]
                if overload <= 0:
                    continue
                hot[edge] = hot[active]
                hot[active] = qubit
                change = (overload + degree - 1) // degree
                for which in range(degree):
                    index = incident[qubit, which]
                    packed[cursor] = index
                    cursor += 1
                    amount = min(change, weights[index])
                    total -= amount
                    weights[index] -= amount
                    overload -= amount
                if overload > 0:
                    restored = True
                tails[active] = cursor
                penalty[active] = change
                active += 1
            if total <= target:
                continue
            if restored:
                start = 0
                for edge in range(active):
                    end = tails[edge]
                    overload = -cap
                    for which in range(start, end):
                        overload += weights[packed[which]]
                    if overload > 0:
                        for which in range(start, end):
                            index = packed[which]
                            amount = min(weights[index], overload)
                            weights[index] -= amount
                            overload -= amount
                            total -= amount
                            if not overload:
                                break
                    start = end
            if total > target:
                if rounds < 0:
                    for index in range(size):
                        if weights[index] and total - weights[index] > target:
                            total -= weights[index]
                            weights[index] = 0
                return write_lp(odd, size, weights, cap, budget, buffer, pos)
    if policy[0] > 0 and 100 * (target - total) <= policy[0] * cap:
        best = policy[1] * cap // 100
        for edge in range(active):
            if penalty[edge] > best and loads[hot[edge]] >= policy[2]:
                best = penalty[edge]
                policy[3] = hot[edge]
    return -1


@register_jitable(cache=True, no_cfunc_wrapper=True)
def analyze(rows, lengths, costs, odd, size, budget, blocked, work, buffer, pos, rounds):
    loads, incident, hot, weights, penalty, choices, packed, tails, conflicts, policy = work
    policy[3] = -1
    nhot = 0
    peak = 1
    for index in range(size):
        row = odd[index]
        for offset in range(lengths[row]):
            qubit = rows[row, offset]
            degree = loads[qubit]
            incident[qubit, degree] = index
            loads[qubit] = degree + 1
            if degree == 1 and not blocked[qubit]:
                hot[nhot] = qubit
                nhot += 1
    result = -1
    if size > budget:
        if not nhot:
            buffer[pos] = 0x20
            result = put(buffer, pos + 1, budget + 1)
            for index in range(budget + 1):
                result = put(buffer, result, odd[index])
        elif rounds < 0 and size < 64:
            result = compact_pack(odd, size, budget, work, nhot, buffer, pos)
        if result < 0 and rounds:
            for edge in range(nhot):
                peak = max(peak, loads[hot[edge]])
            if size > peak * budget:
                weights[:size] = 1
                result = write_lp(odd, size, weights, peak, budget, buffer, pos)
            else:
                result = fractional(odd, size, budget, work, nhot, buffer, pos, rounds)
    chosen = -1
    if result < 0 and policy[3] < 0:
        best = 1.0e100
        for index in range(size):
            row = odd[index]
            price = 0.0
            for offset in range(lengths[row]):
                qubit = rows[row, offset]
                if not blocked[qubit]:
                    price += costs[qubit, loads[qubit]]
            if price < best:
                chosen = row
                best = price
                if price == 0.0:
                    break
    for index in range(size):
        row = odd[index]
        for offset in range(lengths[row]):
            loads[rows[row, offset]] = 0
    return result, chosen


@register_jitable(cache=True, no_cfunc_wrapper=True)
def quickpack(rows, lengths, odd, size, budget, blocked, marks, stamp, chosen, buffer, pos):
    count = 0
    for index in range(size):
        if count + size - index <= budget:
            break
        row = odd[index]
        conflict = False
        for offset in range(lengths[row]):
            qubit = rows[row, offset]
            if marks[qubit] == stamp:
                conflict = True
                break
        if not conflict:
            chosen[count] = row
            count += 1
            if count > budget:
                buffer[pos] = 0x20
                pos = put(buffer, pos + 1, count)
                for which in range(count):
                    pos = put(buffer, pos, chosen[which])
                return pos
            for offset in range(lengths[row]):
                qubit = rows[row, offset]
                if not blocked[qubit]:
                    marks[qubit] = stamp
    return -1
