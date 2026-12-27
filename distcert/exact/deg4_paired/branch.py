"""The choice of record at an open node of the deg4_paired search.

branch looks for as many disjoint odd checks as the remaining budget requires, greedily or with pick, which drops the
odd checks with the most conflicts and returns the shared qubits to split on. resolve replaces conflicting odd checks
by extra checks, and sample collects votes for extra checks during training. If no packing is close, predict or
pivot chooses the odd check to branch on.
"""

import numpy as np
from numba import njit
from ..witness_algebra import ctz, popcount


@njit(inline="always")
def count(bits):
    return popcount(np.uint64(bits))


@njit(inline="always")
def first(bits):
    return np.int64(ctz(np.uint64(bits)))


@njit(inline="always")
def trivial(pivots, selected, weight, vec):
    for word in range(len(vec)):
        vec[word] = 0
    for idx in range(weight):
        col = selected[idx]
        vec[col >> 6] |= np.uint64(1) << np.uint64(col & 63)
    for word in range(len(vec)):
        while vec[word]:
            pivot = word * 64 + first(vec[word])
            if not pivots[pivot, word]:
                return False
            for idx in range(word, len(vec)):
                vec[idx] ^= pivots[pivot, idx]
    return True


@njit(cache=True, no_cfunc_wrapper=True)
def prepare(tables):
    rows, cols, counts, flags, edges, joint, paths, free = tables
    if cols.shape[1] != 4 or rows.shape[1] > 8 or not np.all(counts == 4):
        return np.empty((0, 0), np.int64), np.empty((0, 0), np.int8), np.empty(0, np.float64)
    bridge = np.zeros((len(cols), len(rows)), np.int64)
    internal = np.zeros((len(cols), 16), np.int8)
    for col in range(len(cols)):
        for idx in range(4):
            row = cols[col, idx]
            bridge[col, row] |= 1 << (32 + idx)
            for other in range(len(rows)):
                bridge[col, other] |= (joint[row, other] & ~edges[col, idx]) << (8 * idx)
            for pos in range(idx):
                if count(joint[row, cols[col, pos]]) > 1:
                    for state in range(16):
                        internal[col, state] += 1 - ((state >> idx) & 1) - ((state >> pos) & 1)
    powers = np.exp2(np.arange(-512, 321) / 64.0)
    return bridge, internal, powers


@njit(inline="always")
def predict(odd, total, free, tables, aux, price, scores, stab):
    rows, cols, counts, flags, edges, joint, paths, initial = tables
    neighbors, costs, degrees, widths = stab
    bridge, internal, powers = aux
    best = 1e100
    winner = -1
    for idx in range(total):
        row = odd[idx]
        mask = np.int64(free[row])
        cost = 0.0
        while mask:
            col = rows[row, first(mask)]
            mask &= mask - 1
            hits = 0
            for pos in range(total):
                hits |= flags[col, odd[pos]]
            live = np.uint64(0)
            old = np.uint64(0)
            for pos in range(4):
                bits = np.uint64(free[cols[col, pos]]) << np.uint64(8 * pos)
                live |= bits
                if hits & (1 << pos):
                    old |= bits
            delta = np.int64(internal[col, hits])
            for pos in range(total):
                other = odd[pos]
                if not flags[col, other]:
                    crossed = bridge[col, other] & live
                    delta += count(crossed) - 2 * count(crossed & old)
            discount = 0
            for pos in range(degrees[col]):
                other = neighbors[col, pos]
                benefit = scores[other] + costs[col, pos] - widths[other]
                if benefit >= 0:
                    discount = 1024
                elif benefit == -2:
                    discount += price[7]
            scaled = (count(hits) - 1) * price[5] + price[6] * delta - discount
            cost += powers[512 + max(-512, min(320, scaled))]
            if cost >= best:
                break
        if cost < best:
            best = cost
            winner = row
    return winner


@njit(inline="always")
def charge(odd, total, free, graph, data, slots, price, tables, aux, stab, scores):
    rows, cols, counts, flags, edges, joint, paths, initial = tables
    bridge, internal, powers = aux
    neighbors, costs, degrees, widths = stab
    names, votes, fee, options = data
    for idx in range(total):
        slots[idx] = 0
    for idx in range(total):
        row = odd[idx]
        active = graph[idx] & ((1 << idx) - 1)
        while active:
            pos = first(active)
            active &= active - 1
            other = odd[pos]
            col = rows[row, first(free[row] & joint[row, other])]
            contact = 0
            for entry in range(total):
                contact |= bridge[col, odd[entry]]
            mask = contact >> 32
            available = 0
            for entry in range(4):
                available |= np.int64(free[cols[col, entry]]) << (entry * 8)
            contact &= available
            touches = count(contact)
            gone = count(graph[idx]) + count(graph[pos]) - 2
            scale = price[9] * (touches - 2 * gone) + price[10] * (count(mask) - 2)
            donors = np.int64(options[col, mask])
            while donors:
                dest = first(donors)
                donors &= donors - 1
                if not ((contact >> (dest * 8)) & 255):
                    scale -= price[12]
                    break
            for entry in range(4):
                stabrow = neighbors[col, entry]
                if scores[stabrow] + costs[col, entry] >= widths[stabrow]:
                    scale = -512
            rate = int(1 + (price[11] + fee[row, other] * 16) * powers[512 + max(-512, min(320, scale))])
            slots[128 + 64 * idx + pos] = slots[128 + 64 * pos + idx] = rate
            slots[idx] += rate
            slots[pos] += rate


@njit(inline="always")
def pick(odd, total, need, free, tables, graph, data, limit, pack, children, slots, price, aux, stab, scores, depth):
    rows, cols, counts, flags, edges, joint, paths, initial = tables
    fee = data[2]
    dynamic = price[3] >= 3 and total > need and depth <= price[8]
    static = price[3] >= 3 and not dynamic and total > need
    for idx in range(total):
        row = odd[idx]
        mask = 0
        weighted = 0
        avail = free[row]
        for pos in range(idx):
            mask |= np.int64((avail & joint[row, odd[pos]]) != 0) << pos
        pairs = mask
        while pairs:
            pos = first(pairs)
            pairs &= pairs - 1
            graph[pos] |= 1 << idx
            value = np.int64(fee[row, odd[pos]]) if static else 1
            weighted += value
            slots[pos] += value
        slots[idx] = weighted
        graph[idx] = mask
    chosen = (1 << total) - 1
    if dynamic and total > need + 1:
        pairs = 0
        for idx in range(total):
            pairs += slots[idx]
        if pairs <= 2 * (total - need):
            dynamic = False
    if dynamic:
        charge(odd, total, free, graph, data, slots, price, tables, aux, stab, scores)
    for turn in range(total - need):
        worst = 0
        maximum = 0
        for idx in range(total):
            if slots[idx] > maximum:
                worst = idx
                maximum = slots[idx]
        if maximum == 0:
            break
        chosen ^= 1 << worst
        slots[worst] = 0
        targets = graph[worst] & chosen
        row = odd[worst]
        while targets:
            pos = first(targets)
            targets &= targets - 1
            if dynamic:
                slots[pos] -= slots[128 + 64 * worst + pos]
            else:
                slots[pos] -= fee[row, odd[pos]] if static else 1
    length = 0
    for idx in range(need):
        src = first(chosen)
        chosen &= chosen - 1
        row = odd[src]
        slots[idx] = row
        pack[idx] = row
        hits = graph[src] & chosen
        while hits:
            index = first(hits)
            other = odd[index]
            hits &= hits - 1
            shared = np.int64(joint[row, other] & free[row])
            while shared:
                col = rows[row, first(shared)]
                shared &= shared - 1
                match = -1
                for pos in range(length):
                    if children[pos] == col:
                        match = pos
                if match < 0:
                    if length >= limit:
                        return -1
                    children[length] = col
                    slots[64 + length] = flags[col, row] | flags[col, other]
                    if dynamic and price[13]:
                        slots[80 + length] = slots[128 + 64 * src + index]
                    length += 1
                else:
                    slots[64 + match] = 0
    if dynamic and price[13]:
        for idx in range(1, length):
            pos = idx
            while pos and slots[80 + pos] < slots[79 + pos]:
                slots[80 + pos], slots[79 + pos] = slots[79 + pos], slots[80 + pos]
                slots[64 + pos], slots[63 + pos] = slots[63 + pos], slots[64 + pos]
                children[pos], children[pos - 1] = children[pos - 1], children[pos]
                pos -= 1
    return length


@njit(inline="always")
def resolve(odd, total, free, joint, cols, flags, edges, pack, need, children, length, data, slots):
    names, votes, cost, options = data
    pending = 0
    retained = need
    for step in range(length):
        col = children[step]
        donors = np.int64(options[col, slots[64 + step]])
        done = False
        if donors:
            occupied = 0
            for idx in range(total):
                occupied |= flags[col, odd[idx]]
            donors &= ~occupied
            while donors:
                dest = first(donors)
                donors &= donors - 1
                donor = cols[col, dest]
                common = 0
                for idx in range(retained):
                    common |= joint[donor, slots[idx]]
                if (common & free[donor]) != edges[col, dest]:
                    continue
                for idx in range(need):
                    row = slots[idx]
                    mask = flags[col, row]
                    if mask and pack[idx] == row:
                        name = names[col, first(mask), dest]
                        if name:
                            pack[idx] = name
                            slots[retained] = donor
                            retained += 1
                            done = True
                            break
                if done:
                    break
        if not done:
            children[pending] = col
            pending += 1
    return pending


@njit(inline="always")
def write(out, pos, value):
    out[pos] = value | (128 if value >= 128 else 0)
    out[pos + 1] = value >> 7
    return pos + 1 + (value >= 128)


@njit(inline="always")
def write_pack(out, pos, packs, depth, need):
    out[pos] = 32
    out[pos + 1] = need
    pos += 2
    for idx in range(need):
        pos = write(out, pos, packs[depth, idx])
    return pos


@njit(inline="always")
def greedy(odd, total, free, joint, pack, need):
    size = 0
    for idx in range(total):
        row = odd[idx]
        mask = 0
        for pos in range(size):
            mask |= joint[row, pack[pos]]
        if not (free[row] & mask):
            pack[size] = row
            size += 1
            if size >= need:
                return True
        elif size + total - idx <= need:
            break
    return False


@njit(inline="always")
def pivot(odd, total, free, joint, paths, price):
    best = 1 << 30
    winner = -1
    for idx in range(total):
        row = odd[idx]
        penalty = 0
        overlap = 0
        for pos in range(total):
            other = odd[pos]
            penalty += paths[row, other]
            overlap |= joint[row, other]
        value = 32 * count(free[row]) + price[1] * penalty - price[2] * count(overlap & free[row])
        if value < best:
            best = value
            winner = row
    return winner


@njit(inline="always")
def sample(odd, total, free, joint, cols, flags, edges, need, children, length, votes, slots):
    for step in range(length):
        col = children[step]
        sources = slots[64 + step]
        if sources == 0:
            continue
        remaining = 15
        for idx in range(total):
            remaining ^= flags[col, odd[idx]]
        usable = 0
        while remaining:
            dest = first(remaining)
            remaining &= remaining - 1
            donor = cols[col, dest]
            common = 0
            for idx in range(need):
                common |= joint[donor, slots[idx]]
            if (free[donor] & common) == edges[col, dest]:
                usable |= 1 << dest
        if usable:
            votes[col, sources, usable] += 1


@njit(inline="always")
def branch(odd, total, need, free, tables, pack, children, graph, price, data, slots, aux, scores, stab, depth):
    rows, cols, counts, flags, edges, joint, paths, initial = tables
    mode = price[3]
    if total >= need:
        if mode < 6 and greedy(odd, total, free, joint, pack, need):
            return 0, -1
        if total < 53:
            length = pick(
                odd,
                total,
                need,
                free,
                tables,
                graph,
                data,
                price[0] + 2,
                pack,
                children,
                slots,
                price,
                aux,
                stab,
                scores,
                depth,
            )
            if length > 0 and mode:
                if mode == 1:
                    sample(odd, total, free, joint, cols, flags, edges, need, children, length, data[1], slots)
                else:
                    length = resolve(
                        odd, total, free, joint, cols, flags, edges, pack, need, children, length, data, slots
                    )
            if 0 <= length <= price[0]:
                return length, -1
    if depth <= price[4] and len(aux[0]):
        row = predict(odd, total, free, tables, aux, price, scores, stab)
    else:
        row = pivot(odd, total, free, joint, paths, price)
    mask = np.int64(free[row])
    length = 0
    while mask:
        children[length] = rows[row, first(mask)]
        mask &= mask - 1
        length += 1
    return length, row
