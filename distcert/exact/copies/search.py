"""Witness sampling in connected qubit domains.

grow_compact grows a connected set of qubits in the Tanner graph of H from a random order, preferring qubits that
share many checks with the set. restricted eliminates the columns of H on that set and returns the lightest kernel
vector found among the dependencies and the sums of two of them whose random stabilizer hash (tags) is nonzero, that
is, a probable nontrivial logical operator.
"""

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic
from ..binary import bit


@intrinsic
def popcount(typing_context, value):
    def codegen(context, builder, signature, args):
        return builder.ctpop(args[0])

    return types.uint64(types.uint64), codegen


@intrinsic
def trailing(typing_context, value):
    def codegen(context, builder, signature, args):
        return builder.cttz(args[0], ir.Constant(ir.IntType(1), 0))

    return types.uint64(types.uint64), codegen


@njit(no_cfunc_wrapper=True)
def sparse(words, ncols):
    nrows = len(words)
    rows = np.zeros(nrows + 1, np.int32)
    cols = np.zeros(ncols + 1, np.int32)
    for row in range(nrows):
        for word in range(words.shape[1]):
            value = words[row, word]
            rows[row + 1] += np.int32(popcount(value))
            while value:
                col = 64 * word + int(trailing(value))
                cols[col + 1] += 1
                value &= value - np.uint64(1)
    for row in range(nrows):
        rows[row + 1] += rows[row]
    for col in range(ncols):
        cols[col + 1] += cols[col]
    rq = np.empty(rows[-1], np.int32)
    cq = np.empty(cols[-1], np.int32)
    cursors = cols[:-1].copy()
    for row in range(nrows):
        cursor = rows[row]
        for word in range(words.shape[1]):
            value = words[row, word]
            while value:
                col = 64 * word + int(trailing(value))
                rq[cursor] = col
                cursor += 1
                cq[cursors[col]] = row
                cursors[col] += 1
                value &= value - np.uint64(1)
    return rows, rq, cols, cq


@njit(no_cfunc_wrapper=True)
def packed_columns(cols, incident, nrows):
    result = np.zeros((len(cols) - 1, (nrows + 63) // 64), np.uint64)
    for col in range(len(result)):
        for index in range(cols[col], cols[col + 1]):
            row = incident[index]
            result[col, row >> 6] |= bit(row)
    return result


def growth_buffers(ncols, nrows, edges, size):
    return (
        np.empty(size, np.int32),
        np.empty(ncols, np.uint8),
        np.empty(nrows, np.uint8),
        np.empty(ncols, np.int64),
        np.empty(edges, np.int64),
        np.empty(edges, np.int32),
    )


@njit(no_cfunc_wrapper=True)
def grow_compact(rows, entries, cols, incident, order, buffers, bias):
    ncols = len(order)
    domain, chosen, touched, scores, keys, candidates = buffers
    chosen.fill(0)
    touched.fill(0)
    for index in range(ncols):
        col = order[index]
        scores[col] = -(cols[col + 1] - cols[col]) * bias * ncols - index
    used = 0
    start = 0
    for index in range(len(domain)):
        col = -1
        while used:
            key, candidate = keys[0], candidates[0]
            used -= 1
            tail = keys[used]
            parent = 0
            while 2 * parent + 1 < used:
                child = 2 * parent + 1
                if child + 1 < used and keys[child + 1] > keys[child]:
                    child += 1
                if tail >= keys[child]:
                    break
                keys[parent] = keys[child]
                candidates[parent] = candidates[child]
                parent = child
            keys[parent] = tail
            candidates[parent] = candidates[used]
            if not chosen[candidate] and key == scores[candidate]:
                col = candidate
                break
        if col < 0:
            while chosen[order[start]]:
                start += 1
            col = order[start]
        domain[index] = col
        chosen[col] = 1
        for offset in range(cols[col], cols[col + 1]):
            row = incident[offset]
            if touched[row]:
                continue
            touched[row] = 1
            for slot in range(rows[row], rows[row + 1]):
                other = np.int64(entries[slot])
                if not chosen[other]:
                    scores[other] += 4 * ncols
                    key = scores[other]
                    child = used
                    used += 1
                    while child:
                        parent = (child - 1) // 2
                        if keys[parent] >= key:
                            break
                        keys[child] = keys[parent]
                        candidates[child] = candidates[parent]
                        child = parent
                    keys[child] = key
                    candidates[child] = other
    return domain


def reduction_buffers(nrows, size):
    syndrome_words = (nrows + 63) // 64
    comb_words = (size + 63) // 64
    stride = (comb_words + 3) // 4 * 4
    return (
        np.empty(nrows, np.int32),
        np.empty((size, syndrome_words), np.uint64),
        np.empty((size, stride), np.uint64),
        np.empty(size, np.uint64),
        np.empty(32, np.int32),
        np.empty(32, np.int32),
        np.empty(comb_words, np.uint64),
    )


@njit(no_cfunc_wrapper=True)
def restricted(columns, domain, tags, buffers, cutoff):
    size = len(domain)
    syndrome_words = columns.shape[1]
    pivots, echelon, ops, partial_tags, short, short_weights, best = buffers
    comb_words = len(best)
    pivots.fill(-1)
    ops.fill(0)
    best.fill(0)
    count = 0
    head = 0
    best_weight = cutoff
    for slot in range(size):
        col = domain[slot]
        for ref in range(syndrome_words):
            echelon[slot, ref] = columns[col, ref]
        ops[slot, slot >> 6] = bit(slot)
        tag = tags[col]
        word = 0
        while word < syndrome_words:
            entry = echelon[slot, word]
            while entry:
                pivot = 64 * word + int(trailing(entry))
                index = pivots[pivot]
                if index < 0:
                    pivots[pivot] = slot
                    break
                entry ^= echelon[index, word]
                for ref in range(word + 1, syndrome_words):
                    echelon[slot, ref] ^= echelon[index, ref]
                for ref in range(4):
                    ops[slot, ref] ^= ops[index, ref]
                if index >= 4 * 64:
                    for ref in range(4, 8):
                        ops[slot, ref] ^= ops[index, ref]
                if index >= 8 * 64:
                    for ref in range(8, 12):
                        ops[slot, ref] ^= ops[index, ref]
                tag ^= partial_tags[index]
            echelon[slot, word] = entry
            if entry:
                break
            word += 1
        partial_tags[slot] = tag
        if word != syndrome_words:
            continue
        op = ops[slot, :comb_words]
        weight = 0
        for entry in op:
            weight += int(popcount(entry))
        if tag and weight < best_weight:
            best_weight = weight
            best[:] = op
        for idx in range(count):
            if abs(short_weights[idx] - weight) >= best_weight:
                continue
            other = short[idx]
            if tag == partial_tags[other]:
                continue
            total = 0
            for ref in range((slot >> 6) + 1):
                total += int(popcount(op[ref] ^ ops[other, ref]))
            if total < best_weight:
                best_weight = total
                for ref in range(comb_words):
                    best[ref] = op[ref] ^ ops[other, ref]
        short[head] = slot
        short_weights[head] = weight
        head = (head + 1) % len(short)
        count = min(count + 1, len(short))
    result = np.empty(size, np.int32)
    count = 0
    for slot in range(size):
        if best[slot >> 6] & bit(slot):
            result[count] = domain[slot]
            count += 1
    return result[:count]
