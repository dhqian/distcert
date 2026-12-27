"""Extra checks of the unequal_rows search, chosen from a training run.

sample counts at near-packings which sums of two checks through a shared qubit could replace conflicting odd checks.
greedy picks the most useful pairs and assemble turns them into extra checks and lookup tables. repair uses them to
remove conflicts from a near-packing, and narrow drops the odd checks with the most conflicts and returns the shared
qubits to split on.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit
from .geometry import first, count


@register_jitable(cache=True, no_cfunc_wrapper=True)
def sample(weight, odd, depth, size, pack, used, branch, chain, qubits, joint, free, touch, position, blocked):
    for step in range(chain):
        col = branch[depth, step]
        sources = 0
        for idx in range(used):
            sources |= touch[col, pack[depth, idx]]
        if count(sources) != 2:
            continue
        donors = 0
        for slot in range(1, qubits[col, 0] + 1):
            donor = qubits[col, slot]
            mask = free[donor] ^ position[col, slot]
            for idx in range(size):
                if donor == odd[depth, idx]:
                    break
            else:
                for idx in range(used):
                    if mask & joint[donor, pack[depth, idx]]:
                        break
                else:
                    donors |= touch[col, donor]
        if donors:
            weight[col, sources, donors] += 1 if blocked[col] else 4


@register_jitable(cache=True, no_cfunc_wrapper=True)
def greedy(qubits, weight, capacity):
    length = len(qubits)
    gain = np.zeros((length, 64), np.int32)
    scores = np.zeros(length, np.int32)
    result = np.empty((capacity, 2), np.int32)
    for col in range(length):
        bound = 1 << qubits[col, 0]
        for source in range(bound):
            for donor in range(bound):
                value = weight[col, source, donor]
                if value:
                    for mask in range(1, bound):
                        if mask & source and mask & donor and count(mask) == 2:
                            gain[col, mask] += value
        scores[col] = gain[col].max()
    for idx in range(capacity):
        col = np.argmax(scores)
        if not scores[col]:
            return result[:idx]
        win = np.argmax(gain[col])
        result[idx, 0] = qubits[col, first(win) + 1]
        result[idx, 1] = qubits[col, first(win & (win - 1)) + 1]
        bound = 1 << qubits[col, 0]
        for source in range(bound):
            if not source & win:
                continue
            for donor in range(bound):
                value = weight[col, source, donor]
                if value and donor & win:
                    weight[col, source, donor] = 0
                    for mask in range(1, bound):
                        if mask & source and mask & donor and gain[col, mask]:
                            gain[col, mask] -= value
        gain[col, win] = 0
        scores[col] = gain[col].max()
    return result


@register_jitable(cache=True, no_cfunc_wrapper=True)
def repair(links, odd, depth, size, pack, used, branch, chain, joint, free, touch, work):
    kept = 0
    fixed = 0
    for step in range(chain):
        col = branch[depth, step]
        source = 0
        if fixed < 8 and links[col, 0, 0]:
            for idx in range(used):
                source |= touch[col, pack[depth, idx]]
        for slot in range(1, links[col, source, 0] + 1):
            offset = 4 * slot - 3
            donor = links[col, source, offset]
            mask = free[donor] ^ links[col, source, offset + 1]
            for idx in range(used):
                if joint[donor, pack[depth, idx]] & mask:
                    break
            else:
                for idx in range(size):
                    if odd[depth, idx] == donor:
                        break
                else:
                    for idx in range(fixed):
                        prev = work[2, idx]
                        if (joint[donor, prev] & mask) or donor == prev:
                            break
                    else:
                        for way in range(2):
                            replace = links[col, source, offset + 2 + way]
                            if not replace:
                                continue
                            oldbit = (source & -source) if way == 0 else (source & (source - 1))
                            for idx in range(used):
                                if touch[col, pack[depth, idx]] == oldbit:
                                    break
                            for pos in range(fixed):
                                if work[1, pos] == idx:
                                    break
                            else:
                                work[1, fixed] = idx
                                work[2, fixed] = donor
                                work[3, fixed] = replace
                                fixed += 1
                                break
                        else:
                            continue
                        break
        else:
            branch[depth, kept] = col
            kept += 1
    for idx in range(fixed):
        pack[depth, work[1, idx]] = work[3, idx]
    return kept


@njit(cache=True, no_cfunc_wrapper=True)
def assemble(checks, qubits, position, weight):
    extra = greedy(qubits, weight, len(checks))
    ids = np.zeros((len(checks), len(checks)), np.int32)
    for idx in range(len(extra)):
        left, right = extra[idx]
        ids[left, right] = ids[right, left] = len(checks) + idx
    priorities = np.zeros((len(checks), len(checks)), np.uint8)
    links = np.zeros((len(qubits), 64, 17), np.int32)
    for col in range(len(qubits)):
        degree = qubits[col, 0]
        for left in range(1, degree):
            for right in range(left + 1, degree + 1):
                src = (1 << (left - 1)) | (1 << (right - 1))
                low = qubits[col, left]
                high = qubits[col, right]
                for slot in range(1, degree + 1):
                    if slot == left or slot == right:
                        continue
                    donor = qubits[col, slot]
                    if ids[low, donor] or ids[high, donor]:
                        links[col, 0, 0] = -1
                        offset = 1 + 4 * links[col, src, 0]
                        links[col, src, 0] += 1
                        links[col, src, offset] = donor
                        links[col, src, offset + 1] = position[col, slot]
                        links[col, src, offset + 2] = ids[low, donor]
                        links[col, src, offset + 3] = ids[high, donor]
                cost = 12 // (1 + links[col, src, 0])
                priorities[low, high] = cost * 8 + first(position[col, left])
                priorities[high, low] = cost * 8 + first(position[col, right])
    return links, priorities, extra


@register_jitable(cache=True, no_cfunc_wrapper=True)
def narrow(checks, free, odd, size, budget, pack, depth, branch, work, pending, priority):
    if size > 56:
        return -1
    pending[depth] = budget + 1
    for idx in range(size):
        row = odd[depth, idx]
        work[0, idx] = row
        weight = 0
        available = free[row]
        for prev in range(idx):
            data = priority[row, work[0, prev]]
            shared = (data >> 3) * ((available >> (data & 7)) & 1)
            weight += shared
            work[1, prev] += shared
        work[1, idx] = weight
    while size > budget + 1:
        worst = 0
        for idx in range(1, size):
            if work[1, idx] >= work[1, worst]:
                worst = idx
        if not work[1, worst]:
            size = budget + 1
            break
        row = work[0, worst]
        size -= 1
        work[0, worst] = work[0, size]
        work[1, worst] = work[1, size]
        available = free[row]
        for idx in range(size):
            data = priority[row, work[0, idx]]
            work[1, idx] -= (data >> 3) * ((available >> (data & 7)) & 1)
    length = 0
    for idx in range(size):
        row = work[0, idx]
        pack[depth, idx] = row
        if not work[1, idx]:
            continue
        mask = 0
        for prev in range(idx):
            data = priority[row, work[0, prev]]
            mask |= (data != 0) << (data & 7)
        mask &= free[row]
        while mask:
            col = checks[row, first(mask) + 1]
            for pos in range(length):
                if branch[depth, pos] == col:
                    break
            else:
                branch[depth, length] = col
                length += 1
                if length > 16:
                    return -1
            mask &= mask - 1
    return length
