"""GF(2) linear algebra for the witness searches, and the padded adjacency tables used throughout the exact search.

sparse turns a binary matrix into padded row and column tables whose column 0 holds the length of each list. factor
computes an echelon form of a check matrix in a given column order, together with random 64-bit qubit tags whose XOR
over every row of that matrix is zero, so that a kernel vector of the other check matrix with a nonzero tag is a
nontrivial logical. systematic and forward build a kernel basis in systematic form from an information set, and
short_pairs, walk and find look for light nontrivial logicals among the basis vectors and sums of two of them; walk
moves between information sets by random pivot exchanges.
"""

import numpy as np
from numba.extending import register_jitable
from numba import njit, types
from numba.extending import intrinsic
from numba.cpython.unsafe.numbers import trailing_zeros as ctz


@intrinsic
def popcount(typingctx, value):
    def codegen(context, builder, sig, args):
        return builder.ctpop(args[0])

    return types.int64(value), codegen


@njit(inline="always", cache=True)
def bit(index):
    return np.uint64(1) << (index & 63)


@njit(cache=True, no_cfunc_wrapper=True)
def unpack(words, size):
    count = np.zeros(size, np.int32)
    longest = 0
    for row in range(len(words)):
        weight = 0
        for idx in range(words.shape[1]):
            field = words[row, idx]
            weight += popcount(field)
            while field:
                count[64 * idx + ctz(field)] += 1
                field &= field - np.uint64(1)
        longest = max(longest, weight)
    rows = np.zeros((len(words), longest + 1), np.int32)
    cols = np.zeros((size, count.max() + 1), np.int32)
    for row in range(len(words)):
        for idx in range(words.shape[1]):
            field = words[row, idx]
            while field:
                col = 64 * idx + ctz(field)
                rows[row, 0] += 1
                rows[row, rows[row, 0]] = col
                cols[col, 0] += 1
                cols[col, cols[col, 0]] = row
                field &= field - np.uint64(1)
    return rows, cols


def sparse(matrix):
    if matrix.flags.f_contiguous and not matrix.flags.c_contiguous:
        return sparse(matrix.T)[::-1]
    size = matrix.shape[1]
    raw = np.packbits(matrix, axis=1, bitorder="little")
    if raw.shape[1] % 8:
        raw = np.pad(raw, ((0, 0), (0, -raw.shape[1] % 8)))
    return unpack(np.ascontiguousarray(raw).view(np.uint64), size)


@njit(cache=True, no_cfunc_wrapper=True)
def factor(rows, order, entropy):
    size = len(order)
    rev = np.empty(size, np.int32)
    for idx in range(size):
        rev[order[idx]] = idx
    width = (size + 63) // 64
    echelon = np.zeros((size, width), np.uint64)
    marked = np.zeros(size, np.uint8)
    scratch = np.empty(width, np.uint64)
    rank = 0
    for row in range(len(rows)):
        scratch[:] = 0
        for pos in range(1, rows[row, 0] + 1):
            col = rev[rows[row, pos]]
            scratch[col >> 6] |= bit(col)
        start = 0
        while start < width:
            if not scratch[start]:
                start += 1
                continue
            pivot = 64 * start + np.int64(ctz(scratch[start]))
            if not marked[pivot]:
                for idx in range(start, width):
                    echelon[pivot, idx] = scratch[idx]
                rank += 1
                marked[pivot] = 1
                break
            for idx in range(start, width):
                scratch[idx] ^= echelon[pivot, idx]
    tag = np.zeros(size, np.uint64)
    for col in range(size - 1, -1, -1):
        if not marked[col]:
            tag[order[col]] = entropy[col]
            continue
        value = np.uint64(0)
        for idx in range(col >> 6, width):
            field = echelon[col, idx]
            while field:
                value ^= tag[order[64 * idx + ctz(field)]]
                field &= field - np.uint64(1)
        tag[order[col]] = value
    return echelon, marked, rank, tag, rev


@njit(cache=True, no_cfunc_wrapper=True)
def systematic(echelon, marked, rank, order, tag):
    size, width = echelon.shape
    dim = size - rank
    pivots = np.empty(rank, np.int32)
    free = np.empty(dim, np.int32)
    indexes = np.empty(size, np.int32)
    pivotmask = np.zeros(width, np.uint64)
    count = 0
    for col in range(size):
        if marked[col]:
            pivots[count] = order[col]
            indexes[col] = count
            count += 1
        else:
            free[col - count] = order[col]
            indexes[col] = col - count
    basis = np.zeros((dim, max(1, (rank + 63) // 64)), np.uint64)
    labels = tag[free]
    even = True
    for col in range(size - 1, -1, -1):
        if not marked[col]:
            continue
        for start in range(col >> 6, width):
            field = echelon[col, start] & pivotmask[start]
            while field:
                pivot = 64 * start + np.int64(ctz(field))
                for idx in range(start, width):
                    echelon[col, idx] ^= echelon[pivot, idx]
                field &= field - np.uint64(1)
            field = echelon[col, start] & ~pivotmask[start]
            if start == col >> 6:
                field ^= bit(col)
            loc = indexes[col]
            while field:
                row = indexes[64 * start + ctz(field)]
                basis[row, loc >> 6] |= bit(loc)
                labels[row] ^= tag[order[col]]
                field &= field - np.uint64(1)
        pivotmask[col >> 6] |= bit(col)
    for row in range(dim):
        parity = 1
        for idx in range(basis.shape[1]):
            parity += popcount(basis[row, idx])
        if parity & 1:
            even = False
            break
    return (basis, labels, free, pivots), even


@njit(cache=True, no_cfunc_wrapper=True)
def even_kernel(echelon, marked):
    width = echelon.shape[1]
    work = np.full(width, np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64)
    for col in range(len(marked)):
        if work[col >> 6] & bit(col):
            if not marked[col]:
                return False
            for idx in range(col >> 6, width):
                work[idx] ^= echelon[col, idx]
    return True


@register_jitable(cache=True, no_cfunc_wrapper=True)
def save_support(answer, basis, free, pivots, first, second):
    answer[0] = free[first]
    pos = 1
    if second >= 0:
        answer[1] = free[second]
        pos += 1
    for idx in range(basis.shape[1]):
        field = basis[first, idx]
        if second >= 0:
            field ^= basis[second, idx]
        while field:
            answer[pos] = pivots[64 * idx + ctz(field)]
            pos += 1
            field &= field - np.uint64(1)


@njit(cache=True, no_cfunc_wrapper=True)
def short_pairs(state, best, pairs):
    basis, labels, free, pivots = state
    answer = np.empty(best, np.int32)
    limit = best
    for row in range(len(free)):
        if labels[row]:
            weight = 1
            for idx in range(basis.shape[1]):
                weight += popcount(basis[row, idx])
            if weight < limit:
                limit = weight
                save_support(answer, basis, free, pivots, row, -1)
        if not pairs:
            continue
        for other in range(row):
            if labels[row] == labels[other]:
                continue
            weight = 2
            for idx in range(basis.shape[1]):
                weight += popcount(basis[row, idx] ^ basis[other, idx])
            if weight < limit:
                limit = weight
                save_support(answer, basis, free, pivots, row, other)
    return answer[:limit] if limit < best else answer[:0]


@njit(cache=True, no_cfunc_wrapper=True)
def walk(state, best, steps, seed, choices=1):
    basis, labels, free, pivots = state
    answer = np.empty(best, np.int32)
    limit = best
    np.random.seed(seed)
    width = basis.shape[1]
    for step in range(steps):
        src = np.random.randint(len(free))
        if choices > 1:
            smallest = len(pivots) + 1
            for trial in range(choices):
                probe = np.random.randint(len(free))
                weight = 0
                for idx in range(width):
                    weight += popcount(basis[probe, idx])
                if weight and weight < smallest:
                    smallest = weight
                    src = probe
        start = np.random.randint(width)
        block = start
        while basis[src, block] == 0:
            block += 1
            if block == width:
                block = 0
            if block == start:
                break
        field = basis[src, block]
        if not field:
            continue
        high = field & (np.uint64(0xFFFFFFFFFFFFFFFF) << np.random.randint(64))
        pivot = block * 64 + np.int64(ctz(high if high else field))
        flag = bit(pivot)
        free[src], pivots[pivot] = pivots[pivot], free[src]
        basis[src, block] ^= flag
        for row in range(len(free)):
            if basis[row, block] & flag:
                labels[row] ^= labels[src]
                weight = 1
                for idx in range(width):
                    value = basis[row, idx] ^ basis[src, idx]
                    basis[row, idx] = value
                    weight += popcount(value)
                if labels[row] and weight < limit:
                    limit = weight
                    save_support(answer, basis, free, pivots, row, -1)
        basis[src, block] ^= flag
    return answer[:limit] if limit < best else answer[:0]


@njit(cache=True, no_cfunc_wrapper=True)
def forward(rows, tags, perm):
    size = len(perm)
    blocks = (size + 63) // 64
    rev = np.empty(size, np.int32)
    for idx in range(size):
        rev[perm[idx]] = idx
    order = np.empty(len(rows), np.int32)
    head = np.full(size + 1, -1, np.int32)
    for row in range(len(rows)):
        first = size
        for pos in range(1, rows[row, 0] + 1):
            first = min(first, rev[rows[row, pos]])
        order[row] = head[first]
        head[first] = row
    table = np.zeros((size + 1, blocks), np.uint64)
    exist = np.zeros(size, np.uint8)
    rank = 0
    for first in range(size - 1, -1, -1):
        row = head[first]
        while row >= 0:
            start = first >> 6
            for idx in range(start, blocks):
                table[size, idx] = 0
            for pos in range(1, rows[row, 0] + 1):
                col = rev[rows[row, pos]]
                table[size, col >> 6] |= bit(col)
            while start < blocks:
                if table[size, start] == 0:
                    start += 1
                    continue
                pivot = start * 64 + np.int64(ctz(table[size, start]))
                if not exist[pivot]:
                    rank += 1
                    exist[pivot] = 1
                    table[size, start] ^= bit(pivot)
                    for idx in range(start, blocks):
                        table[pivot, idx] = table[size, idx]
                    break
                table[size, start] ^= bit(pivot)
                for idx in range(start, blocks):
                    table[size, idx] ^= table[pivot, idx]
            row = order[row]
    width = max(1, (rank + 63) // 64)
    pivots = np.empty(rank, np.int32)
    free = np.empty(size - rank, np.int32)
    basis = np.zeros((size, width), np.uint64)
    labels = tags[perm]
    count = 0
    for col in range(size):
        if not exist[col]:
            free[col - count] = perm[col]
            labels[col - count] = labels[col]
            for idx in range(width):
                basis[col - count, idx] = basis[col, idx]
            continue
        pivots[count] = perm[col]
        last = count >> 6
        basis[col, last] |= bit(count)
        count += 1
        for start in range(col >> 6, blocks):
            field = table[col, start]
            while field:
                idx = 64 * start + ctz(field)
                labels[idx] ^= labels[col]
                for slot in range(last + 1):
                    basis[idx, slot] ^= basis[col, slot]
                field &= field - np.uint64(1)
    return basis[: size - rank], labels[: size - rank], free, pivots


@register_jitable(cache=True, no_cfunc_wrapper=True)
def find(state, best, pairs):
    basis, labels, free, pivots = state
    limit = best
    first = second = -1
    width = basis.shape[1]
    pairs = max(0, min(len(free), pairs))
    packed = np.ascontiguousarray(basis[:pairs].T)
    weights = np.empty(pairs, np.int32)
    for row in range(len(free)):
        if labels[row]:
            weight = 1
            for idx in range(width):
                weight += popcount(basis[row, idx])
            if weight < limit:
                limit = weight
                first, second = row, -1
        if row >= pairs:
            continue
        for other in range(row):
            weights[other] = 1000000 if labels[row] == labels[other] else 2
        for idx in range(width):
            word = basis[row, idx]
            for other in range(row):
                weights[other] += popcount(word ^ packed[idx, other])
        closest = limit
        for other in range(row):
            closest = min(closest, np.int64(weights[other]))
        if closest < limit:
            limit = closest
            for other in range(row):
                if weights[other] == limit:
                    first, second = row, other
                    break
    if first < 0:
        return np.empty(0, np.int32)
    answer = np.empty(limit, np.int32)
    save_support(answer, basis, free, pivots, first, second)
    return answer


@njit(cache=True, no_cfunc_wrapper=True)
def probe(rows, tags, perm, best, pairs):
    return find(forward(rows, tags, perm), best, pairs)
