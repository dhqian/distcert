"""Depth-first search of one level for the strip search. The root splits on the free qubits of the root region; deeper
nodes are closed by single-row CLOSE_STAB or by the packings of strips.small, or split on the odd check of least cost.
A node of zero syndrome that is not a stabilizer aborts the level and is submitted as an upper bound."""

import numpy as np
from numba import njit
from .load import emit
from .small import small_pack


@njit(inline="always")
def toggle(col, count, cp, ci, odd, oddpos):
    for idx in range(cp[col], cp[col + 1]):
        row = ci[idx]
        loc = oddpos[row]
        if loc < 0:
            oddpos[row] = count
            odd[count] = row
            count += 1
        else:
            count -= 1
            moved = odd[count]
            odd[loc] = moved
            oddpos[moved] = loc
            oddpos[row] = -1
    return count


@njit(cache=True, _nrt=False)
def stabilizer(included, depth, base, test):
    test[:] = 0
    high = 0
    for idx in range(depth):
        col = included[idx]
        high = max(high, col)
        test[col // 64] |= np.uint64(1) << np.uint64(col % 64)
    for col in range(high, -1, -1):
        word = col // 64
        if (test[word] >> np.uint64(col % 64)) & np.uint64(1):
            if not base[col, word]:
                return False
            for idx in range(word + 1):
                test[idx] ^= base[col, idx]
    return True


@njit(inline="always")
def split(odd, count, costs):
    best = 1 << 55
    selected = odd[0]
    for idx in range(count - 1, -1, -1):
        row = odd[idx]
        score = costs[row]
        if score < best:
            selected = row
            best = score
    return selected


@njit(cache=True, _nrt=False)
def walk(limit, graph, scratch, work, roots, params, stats, out, local):
    hp, hi, cp, ci, gp, gi, sizes, top, _, _, _, _, words, bit, base, _, _ = graph
    odd, oddpos, free, chosen, _, _, _, _, _, _, _, _ = scratch
    state, hits, included, beg, cursor, stop, prices, costs, registers = work
    rp, ri = roots
    depth = registers[0]
    count = registers[1]
    ptr = 0

    while True:
        if ptr + 32 * (limit + 2) + 256 >= len(out):
            registers[0] = depth
            registers[1] = count
            return ptr, 0
        if cursor[depth] >= stop[depth]:
            if not depth:
                return ptr, 1
            for idx in range(beg[depth], stop[depth]):
                col = hi[idx]
                if state[col] == depth + 2:
                    state[col] = 0
                    free[words[col]] |= bit[col]
                    for pos in range(cp[col], cp[col + 1]):
                        costs[ci[pos]] += prices[col]
            depth -= 1
        else:
            if depth == 0:
                col = ri[rp[cursor[0]]]
            else:
                col = hi[cursor[depth]]
                if state[col]:
                    cursor[depth] += 1
                    continue
            over = -1
            state[col] = 1
            free[words[col]] ^= bit[col]
            chosen[words[col]] |= bit[col]
            included[depth] = col
            count = toggle(col, count, cp, ci, odd, oddpos)
            for pos in range(cp[col], cp[col + 1]):
                costs[ci[pos]] -= prices[col]
            for idx in range(gp[col], gp[col + 1]):
                gen = gi[idx]
                hits[gen] += 1
                twice = 2 * hits[gen]
                if twice > sizes[gen] or (twice == sizes[gen] and state[top[gen]] != 1):
                    over = gen
            stats[0] += 1
            budget = limit - depth - 1
            if count == 0 and budget >= 0:
                if not stabilizer(included, depth + 1, base, scratch[5]):
                    registers[0] = depth + 1
                    return ptr, -1
            elif budget > 0:
                if over >= 0:
                    out[ptr] = 0x24
                    out[ptr + 1] = 1
                    ptr = emit(out, ptr + 2, over)
                    stats[1] += 1
                else:
                    nxt = small_pack(graph, local, scratch, budget, count, out, ptr, stats, params)
                    if nxt == ptr:
                        row = split(odd, count, costs)
                        out[ptr] = 0x10
                        ptr = emit(out, ptr + 1, row)
                        depth += 1
                        beg[depth] = hp[row]
                        cursor[depth] = hp[row]
                        stop[depth] = hp[row + 1]
                        stats[4] += 1
                        continue
                    ptr = nxt
        col = included[depth]
        chosen[words[col]] ^= bit[col]
        count = toggle(col, count, cp, ci, odd, oddpos)
        for idx in range(gp[col], gp[col + 1]):
            hits[gi[idx]] -= 1
        state[col] = depth + 2
        cursor[depth] += 1


def run(level, graph, root, op, params, ctx):
    graph, local = graph
    count = len(graph[0]) - 1
    size = len(graph[2]) - 1
    cols = graph[9].shape[1] + 2
    spare = (np.empty(cols, np.uint64), np.empty(size, np.int32), np.empty(size, np.int32), np.empty(32, np.int32))
    scratch = (
        np.empty(count, np.int32),
        np.full(count, -1, np.int32),
        np.full(cols, ~np.uint64(0), np.uint64),
        np.zeros(cols, np.uint64),
        np.empty(2 * level + 34, np.int32),
        np.empty(cols, np.uint64),
        np.empty(cols, np.uint64),
        np.zeros(len(graph[9]), np.int32),
        spare,
        np.empty(count, np.int32),
        np.empty(count, np.int32),
        np.empty(count, np.int32),
    )
    prices = np.maximum(4, params[1] - params[2] * np.diff(graph[2]) - ((graph[15] * params[3]) >> 10)).astype(np.int32)
    costs = np.bincount(graph[3], np.repeat(prices, np.diff(graph[2])), minlength=count).astype(np.int32)
    work = (
        np.zeros(size, np.int32),
        np.zeros(len(graph[6]), np.int32),
        np.zeros(level + 2, np.int32),
        np.zeros(level + 2, np.int32),
        np.zeros(level + 2, np.int32),
        np.zeros(level + 2, np.int32),
        prices,
        costs,
        np.zeros(2, np.int64),
    )
    work[5][0] = len(root[0]) - 1
    out = np.empty(262144 + 32 * (level + 2), np.uint8)
    stats = np.zeros(32, np.int64)
    head = op
    while True:
        length, done = walk(level, graph, scratch, work, root, params, stats, out, local)
        if done != 0:
            ctx.proof(head + out[:length].tobytes() + (b"\2" if done == 1 else b"\3"))
            if done == -1 and work[-1][0] < ctx.upper_bound:
                ctx.submit(work[2][: work[-1][0]].tolist())
            return done, stats
        ctx.proof(head + out[:length].tobytes())
        head = b""
        if ctx.time_left() < 0.01:
            ctx.proof(b"\3")
            return 0, stats
