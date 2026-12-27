"""Proof search for the opening levels 12 and 14, with checks and free qubits stored as masks of four 64-bit words.

advance walks the tree of one level from the symmetry orbits at the root. A node is closed by short-tail completion
(CLOSE_TAIL) or by packing odd checks (CLOSE_PACK), possibly after branching on the few qubits where the packed checks
overlap (SPLIT_QUBIT); otherwise it branches on the odd check with the fewest free qubits outside its contacts with
the other odd checks (SPLIT_CHECK). opening writes these levels and stops at the first nontrivial logical, which it
submits as a witness.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .witness_algebra import bit, ctz, popcount
from .trees import write, emit_pack, in_span
from .main_kernel import tail, incidence, narrow, narrow_memory


@register_jitable(cache=True, no_cfunc_wrapper=True)
def pack(active, count, budget, stored, depth, branch, matrix, free):
    used = 0
    todo = np.uint64(0)
    left = center = right = high = np.uint64(0)
    free0, free1, free2 = free[0, 0], free[0, 1], free[0, 2]
    free3 = free[0, 3]
    for idx in range(count):
        row = active[idx]
        first, second, third = matrix[row, 0], matrix[row, 1], matrix[row, 2]
        fourth = matrix[row, 3]
        if (first & left) | (second & center) | (third & right) | (fourth & high):
            todo |= bit(idx)
            continue
        stored[depth, used] = row
        used += 1
        if used > budget:
            return 0
        left |= first & free0
        center |= second & free1
        right |= third & free2
        high |= fourth & free3
    size = 0
    while used <= budget:
        best = 13 - size
        pick = -1
        field = todo
        while field:
            idx = np.int64(ctz(field))
            row = active[idx]
            cost = (
                popcount(matrix[row, 0] & left) + popcount(matrix[row, 1] & center) + popcount(matrix[row, 2] & right)
            )
            cost += popcount(matrix[row, 3] & high)
            if cost < best:
                best = cost
                pick = idx
                if cost == 0 or cost == 1 and not size:
                    break
            field &= field - np.uint64(1)
        if pick < 0:
            return -1
        todo ^= bit(pick)
        row = active[pick]
        stored[depth, used] = row
        used += 1
        first, second, third = matrix[row, 0], matrix[row, 1], matrix[row, 2]
        overlap0, overlap1, overlap2 = first & left, second & center, third & right
        fourth = matrix[row, 3]
        overlap3 = fourth & high
        free0 ^= overlap0
        free1 ^= overlap1
        free2 ^= overlap2
        free3 ^= overlap3
        left = (left | first) & free0
        center = (center | second) & free1
        right = (right | third) & free2
        high = (high | fourth) & free3
        for block in range(4):
            overlap = (overlap0, overlap1, overlap2, overlap3)[block]
            while overlap:
                branch[depth, size] = block * 64 + ctz(overlap)
                size += 1
                overlap &= overlap - np.uint64(1)
    return size


@njit(cache=True, no_cfunc_wrapper=True)
def advance(target, buf, problem, touch, state):
    data, cols, _, _, span, layout = problem
    rows, _, roots, orbit, hashes, filt, _, _, _ = data
    joint = layout[0]
    matrix, free, _ = layout[5]
    meta, _, _, _, _, _, path, split, ptr, _, stored, _, branch, _, _, pending, _, history, counts, syndromes = state
    depth = meta[0]
    offset = 0
    while offset < len(buf) - 64 - 12 * target:
        if depth == 0:
            root = ptr[0]
            if root == len(roots):
                buf[offset] = 2
                return offset + 1, 1
            qubit = roots[root]
            ptr[0] += 1
            free[0, :] = np.uint64(0)
            for col in range(len(cols)):
                if orbit[col] >= root:
                    free[0, col >> 6] |= bit(col)
        else:
            row = split[depth]
            if row < 0 and ptr[depth] < -row:
                qubit = branch[depth, ptr[depth]]
                ptr[depth] += 1
                buf[offset] = 18
                offset = write(buf, offset + 1, qubit)
            elif row >= 0 and pending[depth]:
                qubit = rows[row, ctz(pending[depth]) + 1]
                pending[depth] &= pending[depth] - np.uint64(1)
            else:
                if row < 0:
                    offset = emit_pack(buf, offset, stored, depth, target - depth, False)
                    for pos in range(-row):
                        col = branch[depth, pos]
                        free[0, col >> 6] ^= bit(col)
                else:
                    mask = np.uint64(ptr[depth])
                    while mask:
                        col = rows[row, ctz(mask) + 1]
                        free[0, col >> 6] ^= bit(col)
                        mask &= mask - np.uint64(1)
                depth -= 1
                continue
        weight = depth + 1
        budget = target - weight
        free[0, qubit >> 6] ^= bit(qubit)
        syndrome = syndromes[depth] ^ hashes[qubit]
        if not budget and syndrome:
            continue
        fresh = bit(cols[qubit, 0]) - np.uint64(1)
        active = history[weight]
        count = 0
        for pos in range(counts[depth]):
            row = history[depth, pos]
            incoming = touch[qubit, row]
            fresh ^= np.uint64(incoming)
            active[count] = row
            count += incoming == 0
        while fresh:
            active[count] = cols[qubit, ctz(fresh) + 1]
            count += 1
            fresh &= fresh - np.uint64(1)
        path[depth] = qubit
        if count == 0:
            if not in_span(path, weight, *span):
                buf[offset] = 3
                return offset + 1, -weight
            continue
        if not budget:
            continue
        if budget <= 2 and tail(active[count - 1], qubit, rows, hashes, filt, syndrome, budget):
            buf[offset] = 38
            offset = write(buf, offset + 1, active[count - 1])
            continue
        width = -1
        if budget < count < 64:
            width = pack(active, count, budget, stored, weight, branch, matrix, free)
        if not width:
            offset = emit_pack(buf, offset, stored, weight, budget, False)
            continue
        depth = weight
        syndromes[depth] = syndrome
        counts[depth] = count
        if width > 0:
            split[depth] = -width
            ptr[depth] = 0
        else:
            best = 100000
            for idx in range(count):
                cand = active[idx]
                contact = np.uint64(0)
                for pos in range(count):
                    contact |= np.uint64(joint[cand, active[pos]])
                avail = np.uint64(0)
                for pos in range(1, rows[cand, 0] + 1):
                    col = rows[cand, pos]
                    avail |= np.uint64(bool(free[0, col >> 6] & bit(col))) << np.uint64(pos - 1)
                cost = popcount(avail & ~contact)
                if cost < best:
                    best = cost
                    row = cand
                    pending[depth] = avail
                    ptr[depth] = avail
            split[depth] = row
            buf[offset] = 16
            offset = write(buf, offset + 1, row)
    meta[0] = depth
    return offset, 0


def opening(proof):
    run = proof.run
    problem = narrow(proof.problem)
    data, cols, stabs = problem[:3]
    touch = incidence(data[0], cols)
    for target in (12, 14):
        if run.upper <= target:
            break
        state = narrow_memory(len(cols), len(data[0]), len(stabs), target, False)
        prefix = proof.prefix + bytes([1, target]) + proof.split
        proof.prefix = b""
        while True:
            length, status = advance(target, run.buf, problem, touch, state)
            if status < 0:
                run.submit(proof.side, state[6][:-status])
            run.ctx.proof(proof.name, prefix + run.buf[:length].tobytes())
            prefix = b""
            if status < 0:
                return
            if status:
                break
        proof.bound = target + 2
