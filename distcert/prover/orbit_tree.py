"""Resumable depth-first writer of the search tree of one level for orbit_graph. run_chunk() walks the subtrees of the
orbit representatives in turn, keeps the list of odd checks up to date, writes SPLIT_CHECK, SPLIT_CHECK_ORD,
SPLIT_QUBIT, CLOSE_STAB and the packing closures of orbit_pack, orbit_pack1024 and orbit_pack_vec into a byte buffer,
and returns when the buffer is nearly full, when the level is done, or at a node of zero syndrome that is not a
stabilizer."""

import numpy as np
from numba import njit
from .orbit_pack import pack, put, bit
from .orbit_pack1024 import border, remember
from . import orbit_pack_vec
from .front.sparse.kernels import is_stab


@njit(cache=True, inline="always")
def enter(col, depth, cols, odd, where, num, undo):
    for off in range(1, cols[col, 0] + 1):
        row = cols[col, off]
        prev = where[row]
        undo[depth, off] = prev
        if prev < 0:
            odd[num] = row
            where[row] = num
            num += 1
        else:
            num -= 1
            moved = odd[num]
            odd[prev] = moved
            where[moved] = prev
            where[row] = -1
    return num


@njit(cache=True, inline="always")
def leave(col, depth, cols, odd, where, num, undo):
    for off in range(cols[col, 0], 0, -1):
        row = cols[col, off]
        prev = undo[depth, off]
        if prev < 0:
            num -= 1
            where[row] = -1
        else:
            if prev < num:
                moved = odd[prev]
                odd[num] = moved
                where[moved] = num
            odd[prev] = row
            where[row] = prev
            num += 1
    return num


@njit(cache=True, inline="always")
def stab_hit(col, lines, dual, hits, banned, delta, free, cols, rates, totals):
    witness = -1
    for idx in range(1, dual[col, 0] + 1):
        row = dual[col, idx]
        before = hits[row]
        top = lines[row, 1]
        after = before + delta * (1 if top == col and lines[row, 0] % 2 == 0 else 2)
        hits[row] = after
        threshold = lines[row, 0]
        if after >= threshold:
            witness = row
        if (before < threshold - 2) != (after < threshold - 2):
            for off in range(1, threshold + 1):
                other = lines[row, off]
                banned[other] += delta
                if (banned[other] == int(delta > 0)) and (free[other >> 6] & bit(other)):
                    for slot in range(1, cols[other, 0] + 1):
                        totals[cols[other, slot]] += delta * (10 - rates[other, slot])
    return witness


@njit(cache=True, _nrt=False)
def prices(rows, cols, free, cost, prices, values, rates, totals):
    for row in range(len(rows)):
        for idx in range(1, rows[row, 0] + 1):
            prices[row, idx] = cost[rows[row, idx]]
    for iteration in range(1):
        for col in range(len(cols)):
            values[col, 0] = 1000000
            values[col, 1] = 1000000
            values[col, 2] = -1
        for row in range(len(rows)):
            total = 0
            for off in range(1, rows[row, 0] + 1):
                col = rows[row, off]
                if free[col >> 6] & bit(col):
                    total += prices[row, off]
            for off in range(1, rows[row, 0] + 1):
                col = rows[row, off]
                score = total - prices[row, off]
                if score < values[col, 0]:
                    values[col, 1] = values[col, 0]
                    values[col, 0] = score
                    values[col, 2] = row
                elif score < values[col, 1]:
                    values[col, 1] = score
        for row in range(len(rows)):
            totals[row] = 0
            for off in range(1, rows[row, 0] + 1):
                col = rows[row, off]
                first = values[col, int(values[col, 2] == row)]
                val = min(first, 950)
                prices[row, off] = max(1, cost[col] * (100 + val) // 600)
                if free[col >> 6] & bit(col):
                    totals[row] += prices[row, off]
                    for slot in range(1, cols[col, 0] + 1):
                        if cols[col, slot] == row:
                            rates[col, slot] = prices[row, off]
                            break


@njit(cache=True, _nrt=False)
def choose(odd, num, totals, paths):
    best = 1 << 30
    dest = -1
    for idx in range(num):
        row = odd[idx]
        score = totals[row]
        if len(paths):
            for off in range(num):
                score += paths[row, odd[off]]
        if score < best:
            best = score
            dest = row
            if best == 0:
                break
    return dest


@njit(cache=True, _nrt=False)
def run_chunk(out, limit, tables, work, stable, groups, frames, binary, algebra, rating, saved):
    rows, cols, labels, base = tables
    rates, totals, paths = rating[0], rating[1], rating[2]
    odd, where, taken, free, chosen, lost, subs, cost, banned = work
    lines, dual, hits = stable
    starts, points, roots = groups
    meta, picked, next_child, total, moves, undo, rate, values, widths = frames
    depth, weight, num, root, nodes = meta[0], meta[1], meta[2], meta[3], meta[4]
    pos = 0
    status = 0
    while pos < len(out) - 65536:
        if depth >= 0:
            prev = picked[depth]
            if prev >= 0:
                num = leave(prev, depth, cols, odd, where, num, undo)
                stab_hit(prev, lines, dual, hits, banned, -1, free, cols, rates, totals)
                weight -= 1
        if depth <= 0:
            if root >= 0:
                part = roots[root]
                for idx in range(starts[part] + 1, starts[part + 1]):
                    col = points[idx]
                    free[col >> 6] ^= bit(col)
                    for slot in range(1, cols[col, 0] + 1):
                        widths[cols[col, slot]] -= 1
                        totals[cols[col, slot]] -= rates[col, slot]
            root += 1
            if root == len(roots):
                status = 1
                break
            col = points[starts[roots[root]]]
            depth = 0
            if root % (32 if limit <= 12 or (not len(paths) and limit <= 15) else 8) == 0:
                prices(rows, cols, free, cost, rate, values, rates, totals)
        else:
            cursor = next_child[depth]
            if cursor >= total[depth]:
                for idx in range(total[depth]):
                    col = moves[depth, idx]
                    if col >= 0:
                        free[col >> 6] ^= bit(col)
                        for slot in range(1, cols[col, 0] + 1):
                            widths[cols[col, slot]] += 1
                            totals[cols[col, slot]] += 10 if banned[col] else rates[col, slot]
                depth -= 1
                continue
            col = moves[depth, cursor]
            next_child[depth] = cursor + 1
        nodes += 1
        picked[depth] = col
        if col >= 0:
            free[col >> 6] ^= bit(col)
            for slot in range(1, cols[col, 0] + 1):
                widths[cols[col, slot]] -= 1
                totals[cols[col, slot]] -= 10 if banned[col] else rates[col, slot]
            weight += 1
            num = enter(col, depth, cols, odd, where, num, undo)
            witness = stab_hit(col, lines, dual, hits, banned, 1, free, cols, rates, totals)
            if num == 0:
                state, basis, temp = algebra
                state.fill(0)
                for idx in range(depth + 1):
                    if picked[idx] >= 0:
                        state[picked[idx]] = 1
                if is_stab(state, basis, temp):
                    continue
                status = 2
                break
            if weight == limit:
                continue
            if witness >= 0:
                out[pos] = 0x24
                out[pos + 1] = 1
                pos = put(out, pos + 2, witness)
                continue
        budget = limit - weight
        if saved is not None and saved[depth, 0] > int(col >= 0):
            out[pos] = 0x20
            pos = put(out, pos + 1, budget + 1)
            for index in range(budget + 1):
                label = saved[depth, index + 3]
                if col >= 0 and index == saved[depth, 1]:
                    label = saved[depth, 2]
                pos = put(out, pos, label)
            continue
        pivot = -1
        forced = -1
        for idx in range(num):
            if widths[odd[idx]] < 2:
                forced = odd[idx]
                if widths[forced] == 0:
                    break
        if forced >= 0 and widths[forced] == 0:
            out[pos] = 0x10
            pos = put(out, pos + 1, forced)
            continue
        if num >= budget:
            if len(rating) == 4:
                end, pivot = orbit_pack_vec.pack(out, pos, budget, num, tables, work, rating[3])
            elif saved is not None:
                end, pivot = border(out, pos, budget, num, tables, work)
            elif binary and len(paths) != 0:
                end, pivot = pack(out, pos, budget, num, tables, work, binary, True)
            else:
                end, pivot = pack(out, pos, budget, num, tables, work, binary, None)
            if end != pos:
                pos = end
                continue
            if forced >= 0:
                pivot = -1
        depth += 1
        picked[depth] = -1
        next_child[depth] = 0
        if saved is not None:
            saved[depth, 0] = 0
        if pivot >= 0:
            if saved is not None:
                remember(pivot, budget, tables, work, saved, depth)
            out[pos] = 0x12
            pos = put(out, pos + 1, pivot)
            moves[depth, 0] = pivot
            moves[depth, 1] = -1
            total[depth] = 2
        else:
            row = forced if forced >= 0 else choose(odd, num, totals, paths)
            count = 0
            front = 0
            changed = False
            for off in range(1, rows[row, 0] + 1):
                col = rows[row, off]
                if free[col >> 6] & bit(col):
                    moves[depth, count] = col
                    if not len(paths) and forced < 0:
                        for slot in range(1, cols[col, 0] + 1):
                            other = cols[col, slot]
                            if other != row and where[other] >= 0:
                                if count > front:
                                    changed = True
                                    for shift in range(count, front, -1):
                                        moves[depth, shift] = moves[depth, shift - 1]
                                    moves[depth, front] = col
                                front += 1
                                break
                    count += 1
            out[pos] = 0x11 if changed else 0x10
            pos = put(out, pos + 1, row)
            if changed:
                pos = put(out, pos, count)
                for slot in range(count):
                    pos = put(out, pos, moves[depth, slot])
            total[depth] = count
    meta[0], meta[1], meta[2], meta[3], meta[4] = depth, weight, num, root, nodes
    return pos, status


def allocate(tables, lines, dual, cost):
    rows, cols, labels, base = tables
    size = len(cols)
    count = len(rows)

    def vec(length):
        return np.zeros(length, np.int32)

    work = (
        vec(count),
        vec(count) - 1,
        np.zeros(base.shape[1], np.uint64),
        np.full(base.shape[1], np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64),
        vec(2 * count + 1),
        vec(count),
        vec(rows.shape[1]),
        cost,
        vec(size),
    )
    stable = lines, dual, vec(len(lines))
    frames = (
        np.array([-1, 0, 0, -1, 1], np.int64),
        vec(size + 2),
        vec(size + 2),
        vec(size + 2),
        np.empty((size + 2, max(2, rows.shape[1])), np.int32),
        np.empty((size + 2, cols.shape[1]), np.int32),
        np.empty_like(rows),
        np.empty((size, 3), np.int32),
        rows[:, 0].copy(),
    )
    return work, stable, frames
