"""Depth-first search of one level for the wide search. The children of the root are the orbit groups. run() writes
CLOSE_STAB (including the equality case), the packings of wide.pack, SPLIT_QUBIT (singly, or as a chain that excludes
the queued qubits before a saved closure) and SPLIT_CHECK, and returns when the level is done, when the output buffer
is nearly full or at a node of zero syndrome. level() writes LEVEL and the root SPLIT_SYM and ends the level with END,
or with ABORT at a nontrivial logical or when the time runs out."""

import numpy as np
from numba import njit
from .pack import bitmask, pack
from .terms import put
from .blocks import words_for


@njit(cache=True, _nrt=False)
def toggle(bit, cols, degrees, odd, flags, qty, dual, mult, hits, change):
    for slot in range(degrees[bit]):
        row = cols[bit, slot]
        index = flags[row]
        if index < 0:
            flags[row] = qty
            odd[qty] = row
            qty += 1
        else:
            qty -= 1
            last = odd[qty]
            odd[index] = last
            flags[last] = index
            flags[row] = -1
    for slot in range(mult[bit]):
        hits[dual[bit, slot]] += change
    return qty


@njit(cache=True, inline="always")
def set_free(bit, cols, degrees, widths, state, free, code):
    state[bit] = code
    free[bit >> 6] ^= bitmask(bit)
    delta = 1 if code == 0 else -1
    for slot in range(degrees[bit]):
        widths[cols[bit, slot]] += delta


@njit(cache=True, _nrt=False)
def split(odd, qty, widths, rows, cols, degrees, state, flags, sizes, options, assigned, gap):
    best = 1 << 50
    choice = -1
    for pos in range(qty):
        row = odd[pos]
        price = widths[row] * 100
        bonus = options[8] if gap > 4 and options[0] == 4 else 0
        if options[3] or bonus:
            for slot in range(sizes[row]):
                bit = rows[row, slot]
                if state[bit]:
                    if state[bit] == 1 and bonus:
                        price += bonus * assigned[row, slot]
                    continue
                least = 100000
                for place in range(degrees[bit]):
                    other = cols[bit, place]
                    if other != row:
                        least = min(least, widths[other] + 20 * (flags[other] >= 0))
                price += options[3] * least
        if price < best:
            best = price
            choice = row
    return choice


@njit(cache=True, _nrt=False)
def run(bound, checks, stabs, order, starts, layout, space, work, live, stack, control, buf, stats, options):
    rows, sizes, cols, degrees = checks
    stabilizers, weights, dual, mult = stabs
    widths, odd, flags, hits, state, free = live
    kind, index, size, choices, selected, queue, saved = stack
    depth, weight, qty, visits = control[0], control[1], control[2], control[3]
    cursor = 0
    signal = 0

    while depth >= 0:
        if cursor >= len(buf) - 32768:
            break
        item = kind[depth]
        prev = selected[depth]
        if prev >= 0:
            qty = toggle(prev, cols, degrees, odd, flags, qty, dual, mult, hits, -1)
            weight -= 1
            state[prev] = 2
        current = index[depth]
        if item == 0 and prev >= 0:
            for slot in range(starts[current - 1] + 1, starts[current]):
                set_free(order[slot], cols, degrees, widths, state, free, 2)
        if item == 3:
            if current == size[depth]:
                length = queue[depth, 1]
                for pos in range(length):
                    buf[cursor + pos] = saved[depth, pos]
                cursor += length
                for pos in range(current):
                    set_free(queue[depth, 2 + pos], cols, degrees, widths, state, free, 0)
                depth -= 1
                visits += 1
                continue
            buf[cursor] = 18
            cursor = put(buf, cursor + 1, queue[depth, 2 + current])
            visits += int(current > 0)
        if current == size[depth]:
            if item == 0:
                depth = -1
                signal = 1
                break
            for pos in range(1 if item == 2 else current):
                set_free(choices[depth, pos], cols, degrees, widths, state, free, 0)
            depth -= 1
            continue
        bit = -1
        index[depth] = current + 1
        if item == 0:
            bit = order[starts[current]]
        elif item == 3:
            bit = queue[depth, 2 + current]
        elif item != 2 or current == 0:
            bit = choices[depth, current]
        selected[depth] = bit
        visits += 1
        if bit >= 0:
            set_free(bit, cols, degrees, widths, state, free, 1)
            weight += 1
            qty = toggle(bit, cols, degrees, odd, flags, qty, dual, mult, hits, 1)
            if qty == 0:
                stab = False
                for slot in range(mult[bit]):
                    other = dual[bit, slot]
                    if weight == weights[other] and hits[other] == weight:
                        stab = True
                        break
                if not stab:
                    signal = 2
                    break
                continue
            if weight == bound:
                continue
            done = False
            for slot in range(mult[bit]):
                row = dual[bit, slot]
                if hits[row] * 2 > weights[row] or (hits[row] * 2 == weights[row] and state[stabilizers[row, 0]] != 1):
                    buf[cursor] = 36
                    buf[cursor + 1] = 1
                    cursor = put(buf, cursor + 2, row)
                    done = True
                    break
            if done:
                continue
        remaining = bound - weight
        gap = max(0, remaining - qty)
        if options[0] >= 0:
            stats[gap, 6] += 1
            stats[weight, 7] += 1
        if options[0] < 0 and weight == -options[0]:
            for pos in range(qty):
                row = odd[pos]
                for slot in range(sizes[row]):
                    if state[rows[row, slot]] == 1:
                        stats[row, slot] += 1
            continue
        branch = -1
        queue[depth + 1, 0] = 0
        if gap <= options[0] and (not gap or options[2]):
            new, branch = pack(
                rows,
                sizes,
                cols,
                degrees,
                flags,
                odd,
                qty,
                remaining,
                state,
                free,
                layout,
                space,
                work,
                buf,
                cursor,
                stats,
                options,
                queue[depth + 1],
                saved[depth + 1],
            )
            if new > cursor:
                cursor = new
                continue
        depth += 1
        index[depth] = 0
        selected[depth] = -1
        if queue[depth, 0] and depth < len(kind) - bound - 1:
            kind[depth] = 3
            size[depth] = queue[depth, 0]
        elif branch >= 0 and depth < len(kind) - bound - 1 and (qty >= remaining - 2 or depth - weight <= options[6]):
            kind[depth] = 2
            size[depth] = 2
            choices[depth, 0] = branch
            buf[cursor] = 18
            cursor = put(buf, cursor + 1, branch)
        else:
            row = split(odd, qty, widths, rows, cols, degrees, state, flags, sizes, options, layout[4], gap)
            buf[cursor] = 16
            cursor = put(buf, cursor + 1, row)
            kind[depth] = 1
            count = 0
            for pos in range(sizes[row]):
                candidate = rows[row, pos]
                if state[candidate] == 0:
                    choices[depth, count] = candidate
                    count += 1
            size[depth] = count
    control[0], control[1], control[2], control[3] = depth, weight, qty, visits
    return cursor, signal


def allocate(checks, stabs, max_level):
    rows, sizes, cols, degrees = checks
    height = len(rows)
    bits = len(cols)
    words = words_for(bits)
    depth = max_level + 128
    ints = lambda shape: np.zeros(shape, np.int32)
    masks = lambda: np.zeros(words, np.uint64)
    space = (
        masks(),
        masks(),
        ints(height),
        ints(height),
        ints(1024),
        ints((32, 2)),
        ints(32),
        masks(),
        ints(40 * height),
    )
    work = (np.zeros(bits, np.bool_), ints((height, 3)), ints((height, 2)), ints(rows.shape[1]))
    live = (sizes.copy(), ints(height), ints(height), ints(len(stabs[0])), ints(bits), masks())
    stack = (
        ints(depth),
        ints(depth),
        ints(depth),
        ints((depth, rows.shape[1])),
        ints(depth),
        ints((depth, 20)),
        np.empty((depth, 4096), np.uint8),
    )
    return space, work, live, stack, np.zeros(4, np.int64), np.empty(1 << 21, np.uint8)


def basis_of(stabs):
    basis = {}
    for row, length in zip(*stabs[:2]):
        mask = sum(1 << int(bit) for bit in row[:length])
        while mask:
            index = mask.bit_length()
            if index not in basis:
                basis[index] = mask
                break
            mask ^= basis[index]
    return basis


def level(ctx, bound, checks, stabs, order, starts, perms, layout, scratch, options, basis):
    space, work, live, stack, control, buf = scratch
    widths, odd, flags, hits, state, free = live
    widths[:] = checks[1]
    flags.fill(-1)
    hits.fill(0)
    state.fill(0)
    free.fill(np.iinfo(np.uint64).max)
    kind, index, size, choices, selected, queue, saved = stack
    kind[0], index[0], size[0], selected[0] = 0, 0, len(starts) - 1, -1
    control[:] = 0
    stats = np.zeros((max(len(widths), bound + 2) if options[0] < 0 else bound + 2, 32), np.int64)
    cursor = put(buf, 0, 1)
    cursor = put(buf, cursor, bound)
    buf[cursor] = 19
    cursor = put(buf, cursor + 1, len(perms))
    for idx in range(len(perms)):
        cursor = put(buf, cursor, idx)
    ctx.proof(buf[:cursor].tobytes())
    while True:
        cursor, signal = run(bound, checks, stabs, order, starts, layout, *scratch, stats, options)
        if signal == 2:
            if not basis:
                basis.append(basis_of(stabs))
            mask = sum(1 << int(bit) for bit in np.flatnonzero(state == 1))
            while mask and mask.bit_length() in basis[0]:
                mask ^= basis[0][mask.bit_length()]
            if mask:
                signal = 3
        if signal == 1 or signal == 3:
            buf[cursor] = 2 if signal == 1 else 3
            ctx.proof(buf[: cursor + 1].tobytes())
            return signal == 1, control[3] + 1, stats
        if cursor:
            ctx.proof(buf[:cursor].tobytes())
        if ctx.time_left() < 0.003:
            ctx.proof(b"\x03")
            return False, control[3], stats
