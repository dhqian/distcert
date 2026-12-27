"""Depth-first search of one stage of the heavy_columns search. generate() writes CLOSE_STAB (including the equality
case), SPLIT_CHECK, SPLIT_QUBIT and the closures chosen by common.heavy_pack (common.heavy_five for codes of column
weight 5), and returns at the end of the stage, when the output buffer is nearly full or at a node of zero syndrome."""

import numpy as np
from numba import njit
from ...common.heavy_pack import decide, put
from ...common.heavy_five import decide_five


def memory(stage):
    roots, order, rows, cols, gcols, top, weight, labels, bits, neighbors = stage
    size = len(order)
    count = len(rows)
    depth = size + 2
    frames = np.zeros((depth, 4), np.int32)
    frames[0, 0] = frames[0, 3] = -1
    state = np.zeros(size + 1, np.int8)
    used = np.zeros(len(weight), np.int32)
    trail = np.empty(size, np.int32)
    free = np.full(bits.shape[1], np.iinfo(np.uint64).max, np.uint64)
    odd = np.empty(count, np.int32)
    positions = np.full(count, -1, np.int32)
    workspace = (
        np.zeros((6, count + 8), np.int32),
        np.empty(6 * count + rows.shape[1] + 8, np.int32),
        np.zeros(count * 65 + 1, np.int32),
        np.empty(size + rows.shape[1], np.int32),
        np.zeros(size, np.int32),
    )
    return (frames, state, used, trail, free, odd, positions, workspace, np.zeros(5, np.int64))


@njit(cache=True, _nrt=False)
def toggle(cols, bit, odd, positions, length):
    for idx in range(1, cols[bit, 0] + 1):
        row = cols[bit, idx]
        slot = positions[row]
        if slot < 0:
            odd[length] = row
            positions[row] = length
            length += 1
        else:
            length -= 1
            moved = odd[length]
            odd[slot] = moved
            positions[moved] = slot
            positions[row] = -1
    return length


@njit(cache=True, _nrt=False, inline="always")
def hide(bit, free, state, trail, end):
    trail[end] = bit
    free[bit >> 6] ^= np.uint64(1) << np.uint64(bit & 63)
    state[bit] = 1
    return end + 1


@njit(cache=True, _nrt=False)
def generate(stage, mem, params, maximum, output, offset, stats):
    roots, order, rows, cols, gcols, top, weight, labels, bits, neighbors = stage
    frames, state, used, trail, free, odd, positions, workspace, cursor = mem
    depth, end, active, length, nodes = cursor
    limit = len(output) - 64 * (maximum + rows.shape[1] + 1)
    reason = 0
    while offset < limit:
        prev = frames[depth, 3]
        if prev >= 0:
            active -= 1
            length = toggle(cols, prev, odd, positions, length)
            state[prev] = 1
            for idx in range(1, gcols[prev, 0] + 1):
                used[gcols[prev, idx]] -= 1
        kind = frames[depth, 0]
        pos = frames[depth, 1]
        bit = -2
        if kind >= 0:
            while pos < rows[kind, 0]:
                pos += 1
                candidate = rows[kind, pos]
                if not state[candidate]:
                    bit = candidate
                    break
        elif kind == -1:
            if pos < len(roots):
                bit = roots[pos]
                while end < bit:
                    end = hide(end, free, state, trail, end)
                pos += 1
        elif pos < 2:
            bit = -kind - 2 if pos == 0 else -1
            pos += 1
        if bit == -2:
            if depth == 0:
                reason = 1
                break
            base = frames[depth, 2]
            while end > base:
                end -= 1
                deleted = trail[end]
                state[deleted] = 0
                free[deleted >> 6] ^= np.uint64(1) << np.uint64(deleted & 63)
            depth -= 1
            continue
        frames[depth, 1] = pos
        frames[depth, 3] = bit
        nodes += 1
        stab = -1
        if bit >= 0:
            end = hide(bit, free, state, trail, end)
            state[bit] = 2
            length = toggle(cols, bit, odd, positions, length)
            active += 1
            for idx in range(1, gcols[bit, 0] + 1):
                row = gcols[bit, idx]
                used[row] += 1
                if 2 * used[row] > weight[row] or (2 * used[row] == weight[row] and state[top[row]] != 2):
                    stab = row
            if active > maximum:
                continue
            if length == 0:
                reason = 2
                break
            if active == maximum:
                continue
            if stab >= 0:
                output[offset] = 0x24
                output[offset + 1] = 1
                offset = put(output, offset + 2, stab)
                stats[0] += 1
                continue
        remaining = maximum - active
        if isinstance(params, tuple):
            action, offset = decide_five(
                stage, free, odd, positions, length, remaining, workspace, params[0], output, offset, stats
            )
        else:
            action, offset = decide(
                stage, free, state, odd, positions, length, remaining, workspace, params, output, offset, stats
            )
        if action == -1:
            continue
        if action >= 0:
            output[offset] = 0x10
            offset = put(output, offset + 1, action)
            stats[1] += 1
        else:
            output[offset] = 0x12
            offset = put(output, offset + 1, order[-action - 2])
            stats[2] += 1
        depth += 1
        frames[depth, 0] = action
        frames[depth, 1] = 0
        frames[depth, 2] = end
        frames[depth, 3] = -1
    cursor[0] = depth
    cursor[1] = end
    cursor[2] = active
    cursor[3] = length
    cursor[4] = nodes
    return offset, reason
