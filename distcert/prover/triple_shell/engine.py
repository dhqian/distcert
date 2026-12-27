"""Depth-first search of one level for the triple-shell search. The children of the root are the orbit groups (the
caller writes the SPLIT_SYM record). search() writes CLOSE_STAB (including the equality case), the packings of
triple_shell.packing, triple_shell.halo and triple_shell.orbit, SPLIT_QUBIT (the child that excludes the qubit may
reuse a closure found in advance) and SPLIT_CHECK; it stops when the level is done, when the output buffer is full or
at a node of zero syndrome."""

import numpy as np
from numba import njit
from .packing import fast_pack, put
from .halo import half
from .orbit import rotate
from .impact import select


def fresh(problem):
    rows, cols, lens, grows, gcols, glens, order, ends, *_ = problem
    height, width = len(rows), len(order)
    stack = np.empty((width + 2, max(3, rows.shape[1])), np.int32)
    frames = np.zeros((width + 2, 4), np.int32)
    frames[0, 1] = width
    rolling = (
        np.zeros(width, np.uint8),
        np.empty(height, np.int32),
        np.full(height, -1, np.int32),
        np.zeros(len(grows), np.int32),
        lens.copy(),
        frames,
        stack,
        np.zeros(6, np.int64),
        np.empty((width + 2, 2048), np.uint8),
        np.empty(4, np.int32),
        (np.empty((12 * height, 1), np.int32), np.empty(18, np.uint64), np.empty(13, np.int32)),
    )
    work = (
        tuple(np.empty(8, np.uint64) for _ in range(4)),
        np.empty(height, np.int32),
        np.empty(height, np.int32),
        np.empty(4 * width + 4, np.int32),
        np.empty(4 * width + 4, np.int32),
        np.zeros(width, np.int64),
        np.zeros(height, np.int32),
    )
    return rolling, work


@njit(inline="always")
def change(cols, col, remain, neighbors, simple, shift, halo):
    halo[2][col >> 6] ^= np.uint64(1) << np.uint64(col & 63)
    for index in range(3):
        row = cols[col, index]
        remain[row] += shift
        for step in range(1, 3):
            other = cols[col, (index + step) % 3]
            neighbors[row, other >> 6] ^= np.uint64(1) << np.uint64(other & 63)


@njit(inline="always")
def flip(cols, col, odd, where, number):
    for entry in range(3):
        row = cols[col, entry]
        index = where[row]
        if index < 0:
            odd[number] = row
            where[row] = number
            number += 1
        else:
            number -= 1
            moved = odd[number]
            odd[index] = moved
            where[moved] = index
            where[row] = -1
    return number


@njit(cache=True, _nrt=False)
def choose(odd, number, remain, path, options):
    best, choice = 1 << 50, -1
    for index in range(number):
        row = odd[index]
        score = options[2] * remain[row]
        for pos in range(number):
            score += path[row, odd[pos]] * options[3]
        if score < best:
            best, choice = score, row
    return choice


@njit(cache=True, _nrt=False)
def search(problem, rolling, work, limit, data, hist, roots, wide):
    rows, cols, lens, grows, gcols, glens, order, ends, cross, labels, neighbors, path, simple, options, halo = problem
    state, odd, where, touches, remain, frames, stack, saved, stash, marker, pool = rolling
    depth, weight, number, undo, nodes, root = saved
    offset = 0
    code = 0
    capacity = len(data) - 100 * (1 + len(cols))
    while offset < capacity:
        if undo:
            col = frames[depth, 2]
            if col >= 0:
                number = flip(cols, col, odd, where, number)
                state[col] = 2
                if depth == 0:
                    end = frames[0, 0]
                    pos = end - 1
                    while order[pos] != col:
                        change(cols, order[pos], remain, neighbors, simple, -1, halo)
                        state[order[pos]] = 2
                        pos -= 1
                weight -= 1
                for row in gcols[col]:
                    if row < 0:
                        break
                    touches[row] -= 1
            undo = 0
        start = frames[depth, 0]
        if start == frames[depth, 1]:
            if depth == 0:
                for col in order:
                    change(cols, col, remain, neighbors, simple, 1, halo)
                code = 1
                break
            for pos in range(start):
                col = stack[depth, pos]
                if col >= 0:
                    change(cols, col, remain, neighbors, simple, 1, halo)
                    state[col] = 0
            depth -= 1
            undo = 1
            continue
        if depth == 0:
            col = order[start]
            stop = ends[start]
            frames[depth, 0] = stop
            root += 1
        else:
            col = stack[depth, start]
            frames[depth, 0] = start + 1
        frames[depth, 2] = col
        stab = -1
        if col >= 0:
            state[col] = 1
            weight += 1
            number = flip(cols, col, odd, where, number)
            change(cols, col, remain, neighbors, simple, -1, halo)
            for row in gcols[col]:
                if row < 0:
                    break
                touches[row] += 1
                hit = 2 * touches[row]
                if hit > glens[row] or (hit == glens[row] and state[grows[row, 0]] != 1):
                    stab = row
        undo = 1
        nodes += 1
        roots[root] += 1
        budget = limit - weight
        if budget < 0:
            continue
        if number == 0:
            code = 2
            break
        if budget == 0:
            continue
        if col == -2:
            for pos in range(frames[depth, 3]):
                data[offset + pos] = stash[depth, pos]
            offset += frames[depth, 3]
            continue
        gap = min(19, max(0, number - budget + 8))
        if stab >= 0:
            data[offset] = 0x24
            data[offset + 1] = 1
            offset = put(data, offset + 2, stab)
            hist[weight, gap, 6] += 1
            continue
        pivot = -1
        cached = 0
        marker[2] = -1
        if number + min(options[1], options[8]) >= budget:
            offset, tag, size, pivot = fast_pack(problem, state, odd, where, number, budget, work, data, offset, remain)
            if tag:
                hist[weight, gap, tag] += 1
                continue
            if not wide and len(halo[0]) and size + 2 >= budget and size == number and number < budget:
                marker[3] = -1
                if options[15]:
                    result = rotate(
                        rows, cols, where, labels, work[1], size, halo, data, offset, marker, odd, pool, options
                    )
                else:
                    result = half(
                        rows,
                        cols,
                        where,
                        labels,
                        work[1],
                        size,
                        budget,
                        halo,
                        data,
                        offset,
                        1,
                        options[19],
                        marker,
                        odd,
                        0,
                    )
                if result == offset and marker[3] >= 0:
                    pivot = marker[3]
                if result > offset:
                    if marker[0] < 0:
                        offset = result
                        hist[weight, gap, 0] += 1
                        continue
                    cached = result - offset
                    for pos in range(cached):
                        stash[depth + 1, pos] = data[offset + pos]
                    frames[depth + 1, 3] = cached
                    pivot = marker[0]
                    hist[0, 0, 0] += 1
        if pivot >= 0:
            data[offset] = 0x12
            offset = put(data, offset + 1, pivot)
            stack[depth + 1, 0] = pivot
            stack[depth + 1, 1] = -2 if cached else -1
            count = 2
            hist[weight, gap, 7] += 1
        else:
            if options[12] and budget - number >= abs(options[13]):
                choice = select(
                    rows,
                    cols,
                    state,
                    odd,
                    where,
                    number,
                    neighbors,
                    work[0][0],
                    options[12],
                    options[10],
                    3,
                    touches,
                    grows,
                    gcols,
                    glens,
                    options[16],
                )
            else:
                choice = choose(odd, number, remain, path, options)
            data[offset] = 0x10
            offset = put(data, offset + 1, choice)
            count = 0
            for nxt in rows[choice]:
                if nxt < 0:
                    break
                if state[nxt] == 0:
                    stack[depth + 1, count] = nxt
                    count += 1
            hist[weight, gap, 8] += 1
            hist[weight, gap, 9] += count
        if count:
            depth += 1
            frames[depth, 0] = 0
            frames[depth, 1] = count
            undo = 0
    saved[0], saved[1], saved[2] = depth, weight, number
    saved[3], saved[4], saved[5] = undo, nodes, root
    return code, offset


@njit(cache=True, _nrt=False)
def run(problem, rolling, work, limit, data, hist, roots):
    return search(problem, rolling, work, limit, data, hist, roots, False)
