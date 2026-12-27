"""Setup of the strip search. It orders the qubits along one direction of the Tanner graph (from a diffusion started at
a light column), finds disjoint regions along that order, which every nontrivial logical must meet, and builds the
priority order, the pair extra checks, the layout-5 header with the regions and the arrays used by strips.tree."""

import numpy as np
from numba import njit
from ..front.header_fast import body
from ..front.sparse.kernels import packed_basis, leading_zeros


def numbers(mat):
    return [int.from_bytes(row, "little") for row in np.packbits(mat, axis=1, bitorder="little")]


def members(mask):
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def packed(matrix):
    words = (matrix.shape[1] + 63) // 64
    packed_rows = np.zeros((len(matrix), words), np.uint64)
    bits = np.packbits(matrix, axis=1, bitorder="little")
    packed_rows.view(np.uint8)[:, : bits.shape[1]] = bits
    return packed_rows


@njit(cache=True)
def spread(ri, ci, rd, cd, seed):
    coord = np.zeros(len(cd))
    sums = np.zeros(len(rd))
    coord[seed] = 1
    total = cd.sum()
    for turn in range(200):
        sums[:] = 0
        for idx in range(len(ri)):
            sums[ri[idx]] += coord[ci[idx]]
        for row in range(len(rd)):
            if rd[row]:
                sums[row] /= rd[row]
        coord[:] = 0
        for idx in range(len(ri)):
            coord[ci[idx]] += sums[ri[idx]]
        center = coord.sum() / total
        norm = 0.0
        for col in range(len(cd)):
            coord[col] = coord[col] / cd[col] - center
            norm += coord[col] ** 2
        norm = np.sqrt(norm)
        if norm < 1.0e-12 or (turn >= 64 and norm < 0.94):
            return np.empty(0)
        coord /= norm
    return coord


def direction(checks, stabs):
    deg = checks.sum(axis=0)
    both = np.vstack((checks, stabs))
    rows, cols = np.nonzero(both)
    cd = both.sum(axis=0, dtype=np.int64)
    if not cd.all():
        return []
    slow = spread(rows.copy(), cols.copy(), both.sum(axis=1, dtype=np.int64), cd, int(deg.argmin()))
    return np.argsort(slow).tolist()


@njit(cache=True)
def find_section(order, columns, basis, logical_dim):
    words = basis.shape[1]
    width = columns.shape[1]
    support = np.zeros(words, np.uint64)
    pivots = np.zeros((64 * width, width), np.uint64)
    tags = np.zeros((64 * width, words), np.uint64)
    seen = basis.copy()
    residue = np.empty(width, np.uint64)
    mask = np.empty(words, np.uint64)
    for col in order:
        residue[:] = columns[col]
        mask[:] = 0
        mask[col // 64] = np.uint64(1) << np.uint64(col % 64)
        word = width - 1
        while word >= 0:
            if not residue[word]:
                word -= 1
                continue
            pos = word * 64 + 63 - leading_zeros(residue[word])
            if not pivots[pos, word]:
                pivots[pos] = residue
                tags[pos] = mask
                break
            for idx in range(word + 1):
                residue[idx] ^= pivots[pos, idx]
            for idx in range(words):
                mask[idx] ^= tags[pos, idx]
        if word >= 0:
            continue
        row = mask.copy()
        word = words - 1
        while word >= 0:
            if not row[word]:
                word -= 1
                continue
            pos = word * 64 + 63 - leading_zeros(row[word])
            if not seen[pos, word]:
                seen[pos] = row
                for idx in range(words):
                    support[idx] |= mask[idx]
                logical_dim -= 1
                if logical_dim == 0:
                    return support
                break
            for idx in range(word + 1):
                row[idx] ^= seen[pos, idx]
    support[:] = 0
    return support


def section(order, *problem):
    found = find_section(np.asarray(order, np.int64), *problem)
    return int.from_bytes(found.tobytes(), "little")


def chain(order, problem):
    result = []
    while len(result) < 30:
        mask = section(order, *problem)
        if not mask:
            break
        result.append(mask)
        order = [col for col in order if not (mask >> col & 1)]
    return result


def strips(checks, stabs, order):
    total = len(order)
    rank, hb = packed_basis(packed(checks), total)
    count = total - rank - packed_basis(packed(stabs), total)[0]
    if not 1 <= count <= 40:
        return None
    problem = packed(stabs.T), hb, count
    left = chain(order, problem)
    if len(left) < 3:
        return None
    right = chain(order[::-1], problem)
    best = []
    for index in range(len(left) + 1):
        candidates = left[:index]
        used = sum(candidates)
        for other in right:
            if other & used:
                break
            candidates.append(other)
        if len(candidates) > len(best):
            best = candidates
    start = round(1.6 * total / len(best))
    root = section(order[start:], *problem) or left[1]
    return problem, root, best, left, right


def var(number):
    number = int(number)
    out = bytearray()
    while number >= 128:
        out.append(128 | (number & 127))
        number >>= 7
    out.append(number)
    return out


def seq(array):
    return b"".join(map(var, array))


def header(total, count, order, extras, regions):
    data = body(
        total,
        count,
        np.asarray(order, np.int64),
        np.arange(0, 2 * len(extras) + 1, 2),
        extras.reshape(-1),
        np.empty((0, total), np.int64),
    ).tobytes()
    data += b"\0" + var(len(regions))
    data += b"".join(var(mask.bit_count()) + seq(members(mask)) for mask in regions)
    data += bytes(4)
    return b"FDLB\x05" + len(data).to_bytes(4, "little") + data


def incidence(mat, order=None):
    if order is None:
        rows, cols = np.nonzero(mat)
    else:
        rows, cols = np.nonzero(mat[:, order])
        cols = np.asarray(order)[cols]
    starts = np.zeros(len(mat) + 1, dtype=np.int32)
    starts[1:] = np.bincount(rows, minlength=len(mat)).cumsum()
    return starts, cols.astype(np.int32)


def masks(data, width):
    raw = b"".join(item.to_bytes(width * 8, "little") for item in data)
    return np.frombuffer(raw, dtype=np.uint64).reshape(len(data), width).copy()


@njit(cache=True)
def extra_pairs(count, cp, ci):
    pairs = np.empty((count * 64, 2), np.int64)
    used = 0
    table = np.full((count, count), -1, np.int32)
    for col in range(len(cp) - 1):
        for off in range(cp[col], cp[col + 1]):
            first = ci[off]
            for pos in range(cp[col], off):
                second = ci[pos]
                if table[first, second] < 0:
                    table[first, second] = table[second, first] = count + used
                    pairs[used, 0] = first
                    pairs[used, 1] = second
                    used += 1
                    if used == 64 * count:
                        return pairs, table
    return pairs[:used], table


def column_price(checks):
    lengths = checks.sum(axis=1).clip(1)
    return (checks / lengths[:, None]).sum(axis=0)


@njit(cache=True)
def rank_band(cp, ci, remain):
    result = np.empty(len(cp) - 1, np.int32)
    chosen = np.zeros(len(result), np.bool_)
    for step in range(len(result)):
        best = -1
        high = -1
        for col in range(len(result)):
            if chosen[col]:
                continue
            reward = 0.0
            for pos in range(cp[col], cp[col + 1]):
                reward += 10.0 / remain[ci[pos]]
            score = round(reward * 1.0e7)
            if score > high:
                best, high = col, score
        chosen[best] = True
        result[step] = best
        for pos in range(cp[best], cp[best + 1]):
            remain[ci[pos]] -= 1
    return result


def peel(checks, axis, root):
    cols = [col for col in axis if root >> col & 1]
    cp, ci = incidence(checks[:, cols].T)
    result = [cols[index] for index in rank_band(cp, ci, checks.sum(1, dtype=np.int32))]
    cost = column_price(checks)
    return result + sorted([col for col in axis if not (root >> col & 1)], key=lambda col: -round(cost[col], 6))


def compile_graph(checks, stabs, axis, priority, regions, starts):
    count, total = checks.shape
    hp, hi = incidence(checks, priority)
    rank = np.argsort(priority)
    row_order = sorted(range(count), key=numbers(checks[:, axis]).__getitem__)
    cp, ci = incidence(checks.T, row_order)
    gp, gi = incidence(stabs.T)
    highest = (
        np.minimum.reduceat(np.r_[rank[stabs.nonzero()[1]], total], np.r_[0, stabs.sum(1, dtype=int).cumsum()[:-1]])
        if len(stabs)
        else []
    )
    top = np.asarray([priority[index] if index < total else 0 for index in highest], np.int32)
    sizes = stabs.sum(axis=1, dtype=np.int32)
    extras, pair = extra_pairs(count, cp, ci)
    pos = np.argsort(axis).tolist()
    rows = numbers(checks[:, axis])
    rows += [rows[aa] ^ rows[bb] for aa, bb in extras.tolist()]
    rows += [sum(1 << pos[col] for col in members(mask)) for mask in regions]
    words = (total + 63) // 64
    lo = np.asarray([max(0, ((mask & -mask).bit_length() - 1) // 64) for mask in rows], np.int32)
    end = np.asarray([(mask.bit_length() + 63) // 64 for mask in rows], np.int32)
    colpos = np.asarray(pos, np.int32)
    bit = np.left_shift(np.uint64(1), (colpos % 64).astype(np.uint64))
    _, echelon = packed_basis(packed(stabs), total)
    price = np.rint(column_price(checks) * 1000).astype(np.int32)
    graph = (
        hp,
        hi,
        cp,
        ci,
        gp,
        gi,
        sizes,
        top,
        pair,
        masks(rows, words + 2),
        lo,
        end,
        colpos // 64,
        bit,
        echelon,
        price,
        np.asarray(starts, np.int32),
    )
    return graph, extras
