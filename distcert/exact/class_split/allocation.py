"""Fractional packings with class terms for class_split.

allocate gives integer weights to the packed odd checks, to ring terms, and to the class terms that are odd at the
node, greedily and against the loads of the free qubits, and writes a CLOSE_LP record when the weights are large
enough to close the node.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .linear import firstbit


@njit(cache=True, inline="always")
def emit(buf, pos, value):
    while value >= 128:
        buf[pos] = 128 | (value & 127)
        value >>= 7
        pos += 1
    buf[pos] = value
    return pos + 1


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def allocate(buf, pos, label, path, depth, blocked, pack, packed, occupied, length, missing, start, book, work, config):
    active, groups, ptr, ids, masks = book
    load, available, selected, saturated, prices, charge, hit, tax, rows, chosen, shells, rejected, params = work
    cap = abs(config[missing])
    need = cap * missing + 1
    if need > len(selected):
        return -1
    total = 0
    slots = 0
    full = 0
    average = 1.0
    target = len(load) * params[0] / max(1, missing)
    reserve = int(cap * params[4]) if missing >= 10 else 0
    initial = need
    limit = cap + 1
    for col in range(len(load)):
        load[col] = 1 if not blocked[col] else -len(selected)
        charge[col] = 1.0 if not blocked[col] else 0.0
    for idx in range(packed):
        tax[idx] = 0
    if reserve:
        for offset in range(length):
            col = occupied[offset]
            load[col] += cap - reserve
            charge[col] = 0.0
    inserted = 0
    if reserve and len(shells):
        copies = len(shells) // len(rows[1])
        for idx in range(packed):
            row = pack[idx]
            for slot in range(rows[0][row], rows[0][row + 1]):
                if blocked[rows[1][slot]] == 0:
                    continue
                for item in range(slot * copies, (slot + 1) * copies):
                    support = shells[item]
                    weight = max(1, int(cap * params[6] + 0.5))
                    odd = 0
                    cost = 0.0
                    touches = 0
                    for offset in range(1, support[0] + 1):
                        col = support[offset]
                        if not blocked[col]:
                            if not charge[col]:
                                if touches:
                                    weight = 0
                                    break
                                touches += 1
                                weight = min(weight, int(cap * params[7] + 0.5))
                            weight = min(weight, cap - load[col])
                            cost += charge[col]
                        elif 0 < blocked[col] <= depth and path[blocked[col] - 1] == col:
                            odd ^= 1
                    while weight > 1 and cost * prices[cap, weight] > 3.0 * target * average:
                        weight -= 1
                    if weight <= 0 or not odd or inserted >= len(chosen) or need <= weight:
                        continue
                    for offset in range(1, support[0] + 1):
                        col = support[offset]
                        if load[col] > 0 and not charge[col]:
                            load[col] += weight
                        elif load[col] > 0:
                            load[col] += weight
                            average += (prices[cap, load[col]] - charge[col]) / len(load)
                            charge[col] = prices[cap, load[col]]
                    chosen[inserted, 0] = start + groups[-1] + item
                    chosen[inserted, 1] = weight
                    inserted += 1
                    need -= weight
        initial = need
    stripes = 10 if label and reserve else 1
    for step in range((label + 1) * (stripes + int(reserve > 0))):
        segment = step // (label + 1)
        index = label - (step % (label + 1))
        retry = segment == stripes
        if retry and total < need * 0.88:
            return -1
        if stripes == 1 and index < label and total * 3 < need * 2:
            return -1
        first = groups[index]
        width = (groups[index + 1] - first + 63) // 64
        low = (segment * width) // stripes
        high = ((segment + 1) * width) // stripes
        if retry:
            low, high = 0, width
        base = first + low * 64
        end = min(groups[index + 1], first + high * 64)
        width = high - low
        if retry:
            for chunk in range(width):
                available[chunk] = rejected[index, chunk]
        else:
            initial_bits = np.uint64(0xFFFFFFFFFFFFFFFF) if index == label else np.uint64(0)
            for chunk in range(width):
                rejected[index, low + chunk] = 0
                available[chunk] = initial_bits
            for level in range(depth):
                col = path[level]
                for chunk in range(width):
                    available[chunk] ^= masks[index, col, low + chunk]
        for chunk in range(width):
            hit[chunk] = 0
        if reserve:
            for offset in range(length):
                col = occupied[offset]
                for chunk in range(width):
                    overlap = masks[index, col, low + chunk]
                    available[chunk] &= ~(hit[chunk] & overlap)
                    hit[chunk] |= overlap
        else:
            for offset in range(length):
                col = occupied[offset]
                for chunk in range(width):
                    available[chunk] &= ~masks[index, col, low + chunk]
        for offset in range(full):
            col = saturated[offset]
            for chunk in range(width):
                available[chunk] &= ~masks[index, col, low + chunk]
        for chunk in range(width):
            word = available[chunk]
            while word:
                pos_in_word = firstbit(word)
                term = base + (chunk << 6) + pos_in_word
                if term >= end:
                    break
                word &= word - np.uint64(1)
                units = 1
                if missing >= 10:
                    cost = 0.0
                    offset = ptr[term]
                    stop = ptr[term + 1]
                    while offset + 3 < stop:
                        cost += (charge[ids[offset]] + charge[ids[offset + 1]]) + (
                            charge[ids[offset + 2]] + charge[ids[offset + 3]]
                        )
                        offset += 4
                    while offset < stop:
                        cost += charge[ids[offset]]
                        offset += 1
                    touch = hit[chunk] & (np.uint64(1) << np.uint64(pos_in_word))
                    ceiling = average * (target * (0.975 + 0.05 * total / need) - (params[3] if touch else 0.0))
                    if retry:
                        ceiling *= 1.55
                    if cost > ceiling:
                        if not retry:
                            rejected[index, low + chunk] |= np.uint64(1) << np.uint64(pos_in_word)
                        continue
                    if cost < ceiling * 0.6 and total + 1 < need:
                        units = 2
                        for offset in range(ptr[term], ptr[term + 1]):
                            units = min(units, limit - load[ids[offset]])
                    average += cost * (prices[cap, units + 1] - 1.0) / len(load)
                factor = prices[cap, units + 1]
                for offset in range(ptr[term], ptr[term + 1]):
                    col = ids[offset]
                    load[col] += units
                    charge[col] *= factor
                    if load[col] == limit:
                        saturated[full] = col
                        full += 1
                        word &= ~masks[index, col, low + chunk]
                        for tail in range(chunk + 1, width):
                            available[tail] &= ~masks[index, col, low + tail]
                selected[slots] = (start + term) * 128 + units
                slots += 1
                total += units
                if total == need and reserve:
                    need = initial
                    for idx in range(packed):
                        row = pack[idx]
                        peak = 0
                        for slot in range(rows[0][row], rows[0][row + 1]):
                            peak = max(peak, load[rows[1][slot]] - limit + reserve)
                        tax[idx] = peak
                        need += peak
                    if need > len(selected):
                        return -1
                if total == need:
                    buf[pos] = 33
                    pos = emit(buf, pos + 1, cap)
                    pos = emit(buf, pos, slots + packed + inserted)
                    for idx in range(inserted):
                        pos = emit(buf, pos, chosen[idx, 0])
                        pos = emit(buf, pos, chosen[idx, 1])
                    for idx in range(packed):
                        pos = emit(buf, pos, pack[idx])
                        pos = emit(buf, pos, cap - tax[idx])
                    for idx in range(slots):
                        pos = emit(buf, pos, selected[idx] >> 7)
                        buf[pos] = selected[idx] & 127
                        pos += 1
                    return pos
    return -1


def configuration():
    return np.array([1, 1, 2, 3, 4, 5, 7, 9, 13, 16, 13, 14, 17, 20, 26, 32, 40, 47, 55, 68], np.int64)


def table():
    prices = np.zeros((161, 162))
    for cap in range(1, len(prices)):
        prices[cap, 1 : cap + 2] = np.exp(np.arange(cap + 1) * (0.28 + 6.0 / cap))
    return prices
