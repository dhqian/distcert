"""Extra checks learned from nodes sampled during the proof search.

Each candidate is the sum of a check and some of the checks that share a qubit with it. transpose turns the sampled
nodes into bit sets over the samples, mapped and gather propose candidates for each check together with the samples
at which they would help, choose selects a limited set greedily by the number of samples covered per summed check,
and train installs the selection as extra checks of the certificate header.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import popcount, bit, ctz


@njit(cache=True, no_cfunc_wrapper=True)
def mapped(rows, cols, odd, occupied, max_offers):
    words = odd.shape[1]
    pool = np.zeros((len(rows) * max_offers, rows.shape[1] + 1), np.int32)
    benefits = np.zeros((len(pool), words), np.uint64)
    slots = np.empty(words, np.int32)
    available = np.empty(words, np.uint64)
    missing = np.zeros(1024, np.int32)
    previous = np.empty(1024, np.int32)
    local = np.empty((1024, words), np.uint64)
    directions = np.empty((rows.shape[1], 3), np.int32)
    allowed = np.empty((rows.shape[1], 3, words), np.uint64)
    kept = 0
    for center in range(len(rows)):
        size = 0
        for word in range(words):
            if odd[center, word]:
                slots[size] = word
                available[size] = odd[center, word]
                size += 1
        if not size:
            continue
        count = 0
        for pos in range(1, rows[center, 0] + 1):
            col = rows[center, pos]
            if cols[col, 0] != 3:
                for idx in range(size):
                    available[idx] &= ~occupied[col, slots[idx]]
                continue
            part = 0
            for offset in range(1, 4):
                other = cols[col, offset]
                if other == center:
                    continue
                directions[count, part] = other
                for idx in range(size):
                    allowed[count, part, idx] = ~odd[other, slots[idx]]
                for step in range(1, rows[other, 0] + 1):
                    point = rows[other, step]
                    if point != col:
                        for idx in range(size):
                            allowed[count, part, idx] &= ~occupied[point, slots[idx]]
                part += 1
            for idx in range(size):
                allowed[count, 2, idx] = ~occupied[col, slots[idx]]
            count += 1
        if count < 2 or count > 7:
            continue
        for idx in range(size):
            local[0, idx] = available[idx]
        total = 1
        for pos in range(count):
            next_total = 2 * total
            for source in range(total):
                if not missing[source]:
                    missing[next_total] = 1
                    previous[next_total] = source
                    for idx in range(size):
                        local[next_total, idx] = local[source, idx] & allowed[pos, 2, idx]
                    next_total += 1
                missing[total + source] = missing[source]
                for idx in range(size):
                    local[total + source, idx] = local[source, idx] & allowed[pos, 1, idx]
                    local[source, idx] &= allowed[pos, 0, idx]
            total = next_total
        for turn in range(max_offers):
            winner = -1
            best = 0.0
            for option in range(total):
                score = 0
                for idx in range(size):
                    score += popcount(local[option, idx] & available[idx])
                value = score / (count + 1 - missing[option])
                if value > best:
                    winner = option
                    best = value
            if winner < 0:
                break
            for idx in range(size):
                benefits[kept, slots[idx]] = local[winner, idx]
                available[idx] &= ~local[winner, idx]
            length = 1
            pool[kept, 1] = center
            code = winner
            for pos in range(count - 1, -1, -1):
                before = ((pos + 2) << pos) // 2
                which = code // before
                if which == 2:
                    code = previous[code]
                    continue
                code %= before
                row = directions[pos, which]
                for earlier in range(2, length + 1):
                    if pool[kept, earlier] == row:
                        break
                else:
                    length += 1
                    pool[kept, length] = row
            pool[kept, 0] = length
            kept += 1
    return pool[:kept], benefits[:kept]


@njit(cache=True, no_cfunc_wrapper=True)
def gather(rows, cols, odd, occupied, limit, discount, guide):
    words = odd.shape[1]
    offers = np.zeros((len(rows) * limit, rows.shape[1] + 1), np.int32)
    profit = np.zeros((len(offers), words), np.uint64)
    active = np.empty(words, np.int32)
    direction = np.empty((rows.shape[1], cols.shape[1]), np.int32)
    ok = np.empty((rows.shape[1], cols.shape[1], words), np.uint64)
    live = np.empty(words, np.uint64)
    mask = np.empty_like(live)
    chosen = 0
    for center in range(len(rows)):
        length = 0
        for word in range(words):
            if odd[center, word]:
                active[length] = word
                live[length] = odd[center, word]
                length += 1
        if not length:
            continue
        for slot in range(1, rows[center, 0] + 1):
            col = rows[center, slot]
            for idx in range(length):
                ok[slot, 0, idx] = ~occupied[col, active[idx]]
            count = 0
            for pos in range(1, cols[col, 0] + 1):
                part = cols[col, pos]
                if part == center:
                    continue
                count += 1
                direction[slot, count] = part
                for idx in range(length):
                    ok[slot, count, idx] = ~odd[part, active[idx]]
                for step in range(1, rows[part, 0] + 1):
                    point = rows[part, step]
                    if point == col:
                        continue
                    for idx in range(length):
                        ok[slot, count, idx] &= ~occupied[point, active[idx]]
            for idx in range(length):
                available = np.uint64(0)
                for part in range(count + 1):
                    available |= ok[slot, part, idx]
                live[idx] &= available
        for turn in range(limit):
            if not any_bits(live, length):
                break
            for idx in range(length):
                mask[idx] = live[idx]
            used = 1
            offers[chosen, 1] = center
            for iteration in range(rows[center, 0]):
                slot = (iteration + turn * guide) % rows[center, 0] + 1
                col = rows[center, slot]
                best = 0
                winner = 0
                for pos in range(cols[col, 0]):
                    total = 0
                    for idx in range(length):
                        total += popcount(mask[idx] & ok[slot, pos, idx])
                    total *= 100 + discount if not pos else 100
                    if total > best:
                        best = total
                        winner = pos
                for idx in range(length):
                    mask[idx] &= ok[slot, winner, idx]
                if winner:
                    part = direction[slot, winner]
                    for pos in range(2, used + 1):
                        if offers[chosen, pos] == part:
                            break
                    else:
                        used += 1
                        offers[chosen, used] = part
            if used < 2:
                break
            for idx in range(length):
                profit[chosen, active[idx]] = mask[idx]
                live[idx] &= ~mask[idx]
            offers[chosen, 0] = used
            chosen += 1
    return offers[:chosen], profit[:chosen]


@register_jitable(cache=True, no_cfunc_wrapper=True)
def any_bits(mask, length):
    for idx in range(length):
        if mask[idx]:
            return True
    return False


@njit(cache=True, no_cfunc_wrapper=True)
def transpose(rows, cols, samples):
    control, centers, claims, masks = samples
    count = min(control[0], len(centers))
    odd = np.zeros((len(rows), (count + 63) // 64), np.uint64)
    occupied = np.zeros((len(cols), odd.shape[1]), np.uint64)
    for slot in range(count):
        word = slot >> 6
        flag = bit(slot)
        for idx in range(1, centers[slot, 0] + 1):
            odd[centers[slot, idx], word] |= flag
        for idx in range(1, claims[slot, 0] + 1):
            row = claims[slot, idx]
            remain = np.uint64(masks[slot, idx])
            while remain:
                col = rows[row, ctz(remain) + 1]
                occupied[col, word] |= flag
                remain &= remain - np.uint64(1)
    return odd, occupied


@njit(cache=True, no_cfunc_wrapper=True)
def choose(size, pool, benefits, baseline, max_offers, retention):
    table = np.zeros((size, pool.shape[1]), np.int32)
    offers = np.zeros((size, max_offers + 1), np.int32)
    score = np.full(len(pool), 1e20, np.float64)
    initial = np.zeros(len(pool), np.int32)
    seen = np.full(len(pool), -1, np.int32)
    covered = np.zeros(benefits.shape[1], np.uint64)
    left = 4 * size
    used = 0
    while used < size and left > 1:
        best = 0.0
        winner = -1
        for idx in range(len(pool)):
            if score[idx] <= best or pool[idx, 0] > left:
                continue
            if seen[idx] != used:
                total = 0
                for word in range(len(covered)):
                    total += popcount(benefits[idx, word] & ~covered[word])
                if seen[idx] < 0:
                    initial[idx] = total
                seen[idx] = used
                score[idx] = (total + retention * initial[idx]) / pool[idx, 0]
            if score[idx] > best:
                best = score[idx]
                winner = idx
        if winner < 0:
            break
        score[winner] = 0.0
        row = pool[winner, 1]
        offers[row, 0] += 1
        offers[row, offers[row, 0]] = used
        left -= pool[winner, 0]
        table[used] = pool[winner]
        used += 1
        for word in range(len(covered)):
            covered[word] |= benefits[winner, word]
    for source in baseline:
        row = source[1]
        if left >= source[0] and used < size and not offers[row, 0]:
            offers[row, 0] = 1
            offers[row, 1] = used
            table[used] = source
            left -= source[0]
            used += 1
    return offers, table[:used]


def train(proof, max_offers=3, retention=0.1):
    from .learn import install

    data, cols = proof.problem[:2]
    rows = data[0]
    _, baseline, _, _, slack, samples, pairs = proof.problem[-1]
    odd, occupied = transpose(rows, cols, samples)
    pool, benefits = mapped(rows, cols, odd, occupied, max_offers)
    offers, sources = choose(len(rows), pool, benefits, baseline, max_offers, retention)
    return install(proof, offers, sources, slack, 0)
