"""Depth-first search for one level of the paired-blocks proof.

`level` writes LEVEL W and a SPLIT_SYM over the orbit representatives and runs `walk`, which branches with
SPLIT_CHECK on light block terms or with SPLIT_QUBIT and closes nodes with CLOSE_STAB or with the packings of
`packing` (CLOSE_LP). `walk` returns when its buffer is nearly full or at a node without odd terms; `level` then
emits the buffer, and at a nontrivial logical submits it and aborts the level.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .basis import pop, low, put, reduce_row, record
from .packing import assemble, single_assemble


def configuration(duplicate):
    if duplicate:
        return np.array([6, 99, 99, 100, -12, 0, 100, 10, 12, 6, 6, 13, 1, 3, 1, 1, 2, 20, 3], np.int64)
    return np.array([5, 4, 5, 45, -2, 11, 60, 10, -2, 4, 8, 16, 1, 2, 3, 0, 99, 12, 3], np.int64)


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def touch(col, direction, ends, stabilizers, markings):
    ptr, cols, indptr, rows, codes = stabilizers
    charge, refs, kills = markings
    close = -1
    for ix in range(indptr[col], indptr[col + 1]):
        row = np.uint32(rows[ix])
        start = np.uint32(ptr[row])
        end = np.uint32(ptr[row + 1])
        limit = end - start
        old = charge[row]
        new = old + direction * (1 if col == cols[start] else 2)
        charge[row] = new
        if new >= limit:
            close = row
        if new < limit - 2 and old < limit - 2:
            continue
        for entry in range(start, end):
            threshold = limit - 1 if entry == start else limit - 2
            if (new >= threshold) == (old >= threshold):
                continue
            target = np.uint32(cols[entry])
            refs[target] += direction
            if refs[target] == (1 if direction > 0 else 0):
                for side in range(2):
                    edge = np.uint32(ends[target, side])
                    kills[edge >> 6] ^= 1 << (edge & 63)
    return close


@njit(cache=True, inline="always")
def flip(col, ends, links, single, lookup, active, priority, sig, odd, adjacent):
    for side in range(2):
        edge = np.uint32(ends[col, side])
        vertex = edge >> 6
        before = np.uint32(sig[vertex])
        after = before ^ (links[edge, 1] & 1023)
        sig[vertex] = after
        odd[vertex] = lookup[vertex, after]
        flag = 1 << vertex
        if (single[vertex, before] != 0) != (single[vertex, after] != 0):
            priority ^= flag
        if not before or not after:
            active ^= flag
            for loc in range(vertex * 64, vertex * 64 + (links[vertex * 64, 1] >> 16)):
                adjacent[(links[loc, 1] >> 10) & 63] ^= links[loc, 4]
    return active, priority


@njit(cache=True, inline="always")
def toggle(col, ends, free):
    for side in range(2):
        edge = np.uint32(ends[col, side])
        free[edge >> 6] ^= 1 << (edge & 63)


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def decide(params, topo, free, active, sig, odd, adjacent, kills, loads):
    ends, links, bases, single, lookup, small, terms, hits, choices, index, pairs, offset = topo
    used, middle, full = loads
    best = 1000000
    check = -1
    qubit = -1
    while active:
        vertex = low(active)
        active &= active - 1
        mask = free[vertex]
        occupied = used[vertex]
        saturated = full[vertex]
        if params[13] == 3:
            saturated = occupied & (occupied >> 1)
            occupied |= occupied >> 1
        threat = kills[vertex]
        focus = single[vertex, sig[vertex]] & mask
        if focus and not focus & (focus - 1):
            price = (
                params[3]
                + params[4] * pop(focus & adjacent[vertex])
                + params[5] * pop(focus & saturated)
                - params[6] * pop(focus & threat)
            )
            if price < best:
                best = price
                qubit = links[vertex * 64 + low(focus), 0]
                check = -1
        cand = odd[vertex]
        while cand:
            row = (vertex << 6) + low(cand)
            cand &= cand - 1
            support = terms[row, 0] & mask
            if not support:
                return row, -1
            price = (
                params[7] * pop(support)
                + params[8] * pop(support & adjacent[vertex])
                - params[11] * pop(support & threat)
            )
            if price >= best:
                continue
            price += params[9] * pop(support & saturated) + params[10] * pop(support & occupied & ~saturated)
            if price < best:
                best = price
                check = row
                qubit = -1
    return check, qubit


@register_jitable(cache=True, _nrt=False, no_cfunc_wrapper=True)
def pivot(active, full, odd, terms, small, links, simple):
    while active:
        vertex = low(active)
        active &= active - 1
        candidates = odd[vertex] & small[vertex]
        saturated = full[vertex]
        if simple:
            saturated &= (saturated >> 1) & 0x5555555555555555
        while candidates:
            row = (vertex << 6) + low(candidates)
            candidates &= candidates - 1
            block = terms[row, 0] & saturated
            if block and not block & (block - 1):
                return links[(vertex << 6) + low(block), 0]
    return -1


@njit(cache=True, _nrt=False, no_cfunc_wrapper=True)
def walk(buf, limit, order, cuts, topo, stabilizers, params, stack, state, markings, loads, book, work, stats):
    starts, members = cuts
    ends, links, bases, single, lookup, small, terms, hits, choices, index, pairs, offset = topo
    frame, pool, saved = stack
    free, sig, odd, adjacent = state
    depth, top, weight, active, priority = saved
    pos = 0
    while depth >= 0 and pos < len(buf) - 16384:
        base = frame[depth, 0]
        kind = frame[depth, 1]
        if top > base and pool[top - 1] > 0:
            prev = pool[top - 1] - 1
            pool[top - 1] = -prev - 1
            weight -= 1
            touch(prev, -1, ends, stabilizers, markings)
            active, priority = flip(prev, ends, links, single, lookup, active, priority, sig, odd, adjacent)
            if kind == 0:
                for member in range(starts[frame[depth, 2] - 1] + 1, starts[frame[depth, 2]]):
                    col = members[member]
                    toggle(col, ends, free)
                    pool[top] = -col - 1
                    top += 1
        take = -2
        key = frame[depth, 2]
        if kind == 0:
            if key < len(starts) - 1:
                take = members[starts[key]]
                frame[depth, 2] += 1
        elif kind == 1:
            if key:
                take = links[frame[depth, 3] + low(key), 0]
                frame[depth, 2] = key & (key - 1)
        elif key >= -1:
            take = key
            frame[depth, 2] = -1 if key >= 0 else -2
        if take == -2:
            while top > base:
                top -= 1
                toggle(-pool[top] - 1, ends, free)
            depth -= 1
            continue
        stats[0] += 1
        if take >= 0:
            toggle(take, ends, free)
            pool[top] = take + 1
            top += 1
            weight += 1
            active, priority = flip(take, ends, links, single, lookup, active, priority, sig, odd, adjacent)
            close = touch(take, 1, ends, stabilizers, markings)
            if not active:
                break
            if weight >= limit:
                continue
            if close >= 0:
                table = stabilizers[4]
                buf[pos] = 36
                pos += 1
                for idx in range(table[close, 0] + 1):
                    pos = put(buf, pos, table[close, idx])
                stats[1] += 1
                continue
        preferred = priority if params[12] else 0
        if params[13] == 3:
            end = single_assemble(
                buf, pos, topo, active, preferred, free, odd, loads, book, work, 3, limit - weight, params, adjacent
            )
        else:
            end = assemble(
                buf, pos, topo, active, preferred, free, odd, loads, book, work, 2, limit - weight, params, adjacent
            )
        if end > 0:
            pos = end
            stats[2] += 1
            continue
        col = -1
        if -end <= params[18]:
            simple = params[13] == 3
            col = pivot(active, loads[0] if simple else loads[2], odd, terms, small, links, simple)
        if col < 0:
            row, col = decide(params, topo, free, active, sig, odd, adjacent, markings[2], loads)
        else:
            stats[5] += 1
        depth += 1
        frame[depth, 0] = top
        if col >= 0:
            buf[pos] = 18
            pos = put(buf, pos + 1, order[col])
            frame[depth, 1] = 2
            frame[depth, 2] = col
            stats[3] += 1
        else:
            buf[pos] = 16
            pos = put(buf, pos + 1, terms[row, 1])
            frame[depth, 1] = 1
            frame[depth, 2] = terms[row, 0] & free[row >> 6]
            frame[depth, 3] = row & -64
            stats[4] += 1
    saved[0] = depth
    saved[1] = top
    saved[2] = weight
    saved[3] = active
    saved[4] = priority
    return pos


def arrays(order, topo, stabilizers):
    def zero(length):
        return np.zeros(length, np.int64)

    count = len(topo[2])
    width = len(order)
    stack = (zero((width + 2, 4)), zero(width), zero(5))
    state = (topo[2].copy(), zero(count), zero(count), zero(count))
    markings = (zero(len(stabilizers[4])), zero(width), zero(count))
    links = topo[1]
    slots = np.frexp(links[:, 3])[1].astype(np.int64) - 1
    neighbors = ((links[:, 2] << 6) + np.maximum(slots, 0)).astype(np.uint16)
    loads = (zero(count), neighbors, zero(count))
    book = (zero(count), zero(count * 64), zero(2048), zero(topo[-1] + max(topo[-2].shape) + 1), zero(2048))
    work = tuple(zero(64) for index in range(7))
    return stack, state, markings, loads, book, work, zero(10)


def level(ctx, limit, data, root, pivots, params, workspace, buf):
    order, cuts, extras, topo, stabilizers, duplicate = data
    stack, state, markings, loads, book, work, stats = workspace
    frame, pool, saved = stack
    frame[0] = 0
    saved[:] = 0
    stats[:] = 0
    ctx.proof(record(1, limit) + root)
    pos = 0
    while True:
        pos += walk(buf[pos:], limit, order, cuts, topo, stabilizers, params, *workspace)
        if saved[0] < 0:
            buf[pos] = 2
            ctx.proof(buf[: pos + 1].tobytes())
            return True
        if not saved[3]:
            support = order[pool[: saved[1]][pool[: saved[1]] > 0] - 1].tolist()
            if reduce_row(pivots, sum(1 << col for col in support)):
                ctx.submit(support)
                buf[pos] = 3
                ctx.proof(buf[: pos + 1].tobytes())
                return False
        if pos >= len(buf) - 16384:
            ctx.proof(buf[:pos].tobytes())
            pos = 0
        if ctx.time_left() <= 0:
            return False
