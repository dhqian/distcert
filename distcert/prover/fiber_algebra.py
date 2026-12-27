"""GF(2) linear algebra on packed bit rows for fiber_stage. It computes ranks and echelon bases, reduces vectors
modulo rowspace(H), builds the projections of the code onto qubit groups taken from the fiber families
(projections()), and chooses with Accumulator the logical class rows that these projections certify."""

import numpy as np
from numba import njit

from .front.sparse.kernels import leading_zeros
from .fiber_certificate.gf2 import Space, ProjectionAccumulator, support


@njit(cache=True)
def restricted_rank(rp, ri, hp, index=None):
    """Rank of the rows (rp, ri) restricted to the coordinates that are not pivots of the basis hp, which equals
    their rank for rows in ker H such as the rows of G. Rows that reduce to one or two coordinates are eliminated
    first with a union-find structure; the remaining rows are packed and reduced by rank_owned()."""
    n = hp.shape[0] if index is None else index.size
    mapping = np.full(n, -1, np.int64)
    initial = 0
    for q in range(n):
        if (index is None and hp[q, q // 64] == 0) or (index is not None and index[q] < 0):
            mapping[q] = initial
            initial += 1
    filtered_ptr = np.zeros_like(rp)
    filtered_idx = np.empty_like(ri)
    used = 0
    for row in range(rp.size - 1):
        for s in range(rp[row], rp[row + 1]):
            q = mapping[ri[s]]
            if q >= 0:
                filtered_idx[used] = q
                used += 1
        filtered_ptr[row + 1] = used
    rp, ri, n = filtered_ptr, filtered_idx, initial
    parent = np.arange(n + 1, dtype=np.int64)
    remaining = initial
    touched = np.empty(n + 1, np.int64)
    for sweep in range(2):
        before = remaining
        for row in range(rp.size - 1):
            zero = n
            while parent[zero] != zero:
                parent[zero] = parent[parent[zero]]
                zero = parent[zero]
            count = 0
            for s in range(rp[row], rp[row + 1]):
                q = ri[s]
                r = q
                while parent[r] != r:
                    parent[r] = parent[parent[r]]
                    r = parent[r]
                if r == zero:
                    continue
                found = -1
                for t in range(count):
                    if touched[t] == r:
                        found = t
                        break
                if found >= 0:
                    count -= 1
                    touched[found] = touched[count]
                else:
                    touched[count] = r
                    count += 1
            if count == 1:
                parent[touched[0]] = zero
                remaining -= 1
            elif count == 2:
                a, b = touched[:2]
                parent[max(a, b)] = min(a, b)
                remaining -= 1
        if remaining == before:
            break
    labels = np.full(n + 1, -1, np.int64)
    zero = n
    while parent[zero] != zero:
        zero = parent[zero]
    labels[zero] = -2
    count = 0
    for q in range(n):
        r = q
        while parent[r] != r:
            parent[r] = parent[parent[r]]
            r = parent[r]
        if labels[r] == -1:
            labels[r] = count
            count += 1
    rows = np.zeros((rp.size - 1, (count + 63) // 64), np.uint64)
    for row in range(rp.size - 1):
        for s in range(rp[row], rp[row + 1]):
            q = ri[s]
            r = q
            while parent[r] != r:
                r = parent[r]
            p = labels[r]
            if p >= 0:
                rows[row, p // 64] ^= np.uint64(1) << np.uint64(p % 64)
    return initial - remaining + rank_owned(rows, count), count


@njit(cache=True)
def rank_owned(rows, n):
    """Rank of the packed rows by elimination in place; the rows are overwritten."""
    where = np.full(n, -1, np.int64)
    rank = 0
    for i in range(len(rows)):
        high = rows.shape[1] - 1
        while high >= 0:
            if rows[i, high] == 0:
                high -= 1
                continue
            p = high * 64 + 63 - leading_zeros(rows[i, high])
            r = where[p]
            if r < 0:
                where[p] = i
                rank += 1
                break
            for j in range(high + 1):
                rows[i, j] ^= rows[r, j]
    return rank


@njit(cache=True)
def basis_owned(rows, n):
    """Echelon basis of the packed rows, computed in place. For every leading bit, the numerically smallest row with
    that leading bit stays unchanged as the basis row of this pivot, and the other rows are reduced; returns the rank
    and, for every pivot, the index of its basis row (-1 if there is none)."""
    width = rows.shape[1]
    where = np.full(n, -1, np.int64)
    leading = np.full(len(rows), -1, np.int64)
    rank = 0
    for i in range(len(rows)):
        high = width - 1
        while high >= 0 and rows[i, high] == 0:
            high -= 1
        if high < 0:
            continue
        p = high * 64 + 63 - leading_zeros(rows[i, high])
        leading[i] = p
        r = where[p]
        if r < 0:
            where[p] = i
            rank += 1
        else:
            for j in range(high, -1, -1):
                if rows[i, j] != rows[r, j]:
                    if rows[i, j] < rows[r, j]:
                        where[p] = i
                    break
    reserved = np.zeros(len(rows), np.bool_)
    for p in range(n):
        if where[p] >= 0:
            reserved[where[p]] = True
    for i in range(len(rows)):
        if reserved[i] or leading[i] < 0:
            continue
        high = leading[i] // 64
        while high >= 0:
            if rows[i, high] == 0:
                high -= 1
                continue
            p = high * 64 + 63 - leading_zeros(rows[i, high])
            r = where[p]
            if r < 0:
                where[p] = i
                rank += 1
                break
            for j in range(high + 1):
                rows[i, j] ^= rows[r, j]
    return rank, where


@njit(cache=True)
def expand_basis(rows, index):
    basis = np.zeros((index.size, rows.shape[1]), np.uint64)
    for p in range(index.size):
        if index[p] >= 0:
            basis[p] = rows[index[p]]
    return basis


@njit(cache=True)
def reduce_vector(x, basis, index=None):
    high = x.size - 1
    while high >= 0:
        if x[high] == 0:
            high -= 1
            continue
        p = high * 64 + 63 - leading_zeros(x[high])
        r = p if index is None else index[p]
        if r < 0 or basis[r, high] == 0:
            return p
        for j in range(high + 1):
            x[j] ^= basis[r, j]
    return -1


@njit(cache=True)
def group_columns(groups, hp, max_rank, index=None):
    extra = np.zeros((max_rank, hp.shape[1]), np.uint64)
    where = np.full(hp.shape[0] if index is None else index.size, -1, np.int64)
    columns = np.zeros(len(groups), np.int64)
    rank = 0
    for t in range(len(groups)):
        x = np.zeros(hp.shape[1], np.uint64)
        for q in groups[t]:
            x[q // 64] ^= np.uint64(1) << np.uint64(q % 64)
        high, coord = x.size - 1, 0
        while high >= 0:
            if x[high] == 0:
                high -= 1
                continue
            p = high * 64 + 63 - leading_zeros(x[high])
            r = p if index is None else index[p]
            if r >= 0 and hp[r, high] != 0:
                for j in range(high + 1):
                    x[j] ^= hp[r, j]
                continue
            e = where[p]
            if e < 0:
                if rank == max_rank:
                    return columns, -1
                extra[rank] = x
                where[p] = rank
                coord ^= 1 << rank
                rank += 1
                break
            for j in range(high + 1):
                x[j] ^= extra[e, j]
            coord ^= 1 << e
        columns[t] = coord
    return columns, rank


@njit(cache=True)
def valid_groups(groups, gp, gi, m):
    syndrome = np.zeros(m, np.uint8)
    valid = np.ones(len(groups), np.bool_)
    for t in range(len(groups)):
        count = 0
        for q in groups[t]:
            for s in range(gp[q], gp[q + 1]):
                r = gi[s]
                syndrome[r] ^= 1
                count += 1 if syndrome[r] else -1
        valid[t] = count == 0
        if count:
            for q in groups[t]:
                for s in range(gp[q], gp[q + 1]):
                    syndrome[gi[s]] = 0
    return valid


@njit(cache=True)
def kernel_words(root, gp, gi, m):
    size = root.size
    rows = np.zeros((size, (m + 63) // 64), np.uint64)
    tags = np.zeros((size, (size + 63) // 64), np.uint64)
    output = np.empty_like(tags)
    where = np.full(m, -1, np.int64)
    count = 0
    for i in range(size):
        q = root[i]
        for s in range(gp[q], gp[q + 1]):
            r = gi[s]
            rows[i, r // 64] ^= np.uint64(1) << np.uint64(r % 64)
        tags[i, i // 64] = np.uint64(1) << np.uint64(i % 64)
        high = rows.shape[1] - 1
        while high >= 0:
            if rows[i, high] == 0:
                high -= 1
                continue
            p = high * 64 + 63 - leading_zeros(rows[i, high])
            r = where[p]
            if r < 0:
                where[p] = i
                break
            for j in range(high + 1):
                rows[i, j] ^= rows[r, j]
            for j in range(tags.shape[1]):
                tags[i, j] ^= tags[r, j]
        if high < 0:
            output[count] = tags[i]
            count += 1
    return output[:count]


def root_seeds(root, gp, gi, m):
    output = []
    for words in kernel_words(np.asarray(root, np.int64), gp, gi, m):
        bits = int.from_bytes(words.tobytes(), "little")
        value = 0
        while bits:
            bit = bits & -bits
            value ^= 1 << int(root[bit.bit_length() - 1])
            bits ^= bit
        output.append(value)
    return output


def projections(decomposition, gp, gi, m, hp, index=None):
    fibers, families = decomposition
    for a, maps in families:
        root = fibers[a]
        loc = {q: i for i, q in enumerate(root)}
        for seed in sorted(root_seeds(root, gp, gi, m), key=int.bit_count):
            x = np.zeros(hp.shape[1], np.uint64)
            for q in support(seed):
                x[q // 64] ^= np.uint64(1) << np.uint64(q % 64)
            reduced = reduce_vector(x, hp) if index is None else reduce_vector(x, hp, index)
            if reduced < 0:
                continue
            indices = [loc[q] for q in support(seed)]
            groups = np.asarray([[image[i] for i in indices] for image in maps.values()], dtype=np.int64)
            groups = groups[valid_groups(groups, gp, gi, m)]
            if len(groups) <= 1:
                continue
            coords, rank = group_columns(groups, hp, 20) if index is None else group_columns(groups, hp, 20, index)
            if rank < 0:
                continue
            cols = coords.tolist()
            image, checks = Space(), []
            independent, logicals, ys, avecs = Space(), [], [], []
            for t, c in enumerate(cols):
                rem, combo = image.reduce(c, 1 << t)
                if rem:
                    p = rem.bit_length() - 1
                    image.rows[p], image.tags[p] = rem, combo
                else:
                    checks.append(combo)
                if independent.add(c):
                    logicals.append(sum(1 << int(q) for q in groups[t]))
                    ys.append(1 << t)
                    avecs.append(c)
            if logicals:
                yield dict(
                    groups=groups.tolist(),
                    columns=cols,
                    checks=checks,
                    rank=rank,
                    logicals=logicals,
                    ys=ys,
                    avecs=avecs,
                )


@njit(cache=True)
def extend_basis(vectors, hp, extra, where, count, dimension, index=None):
    selected = np.zeros(len(vectors), np.bool_)
    if count == dimension:
        return selected, count
    for i in range(len(vectors)):
        x = vectors[i].copy()
        high = x.size - 1
        while high >= 0:
            if x[high] == 0:
                high -= 1
                continue
            p = high * 64 + 63 - leading_zeros(x[high])
            r = p if index is None else index[p]
            if r >= 0 and hp[r, high] != 0:
                for j in range(high + 1):
                    x[j] ^= hp[r, j]
                continue
            e = where[p]
            if e < 0:
                extra[count] = x
                where[p] = count
                selected[i] = True
                count += 1
                break
            for j in range(high + 1):
                x[j] ^= extra[e, j]
        if count == dimension:
            break
    return selected, count


class Accumulator(ProjectionAccumulator):
    def __init__(self, hp, dimension, index=None):
        super().__init__(None, dimension)
        self.hp = hp
        self.index = index
        self.extra = np.zeros((dimension, hp.shape[1]), np.uint64)
        self.where = np.full(hp.shape[0] if index is None else index.size, -1, np.int64)
        self.count = 0
        self.floor = None

    def add(self, projection, distances):
        pid = len(self.projections)
        self.projections.append(projection)
        new = [(d, v, y, pid) for v, y, d in zip(projection["logicals"], projection["ys"], distances)]
        self.candidates.extend(new)
        if not new:
            return
        # The greedy choice takes candidates by decreasing distance, so if no new candidate is heavier than the
        # earlier ones it can continue from the current basis instead of starting over.
        incremental = self.floor is None or max(c[0] for c in new) <= self.floor
        if incremental:
            candidates = sorted(new, key=lambda c: -c[0])
        else:
            candidates = sorted(self.candidates, key=lambda c: -c[0])
            self.where.fill(-1)
            self.count = 0
            self.selected = []
        size = 8 * self.hp.shape[1]
        packed = b"".join(c[1].to_bytes(size, "little") for c in candidates)
        vectors = np.frombuffer(packed, dtype=np.uint64).reshape(len(candidates), -1).copy()
        if self.index is None:
            chosen, self.count = extend_basis(vectors, self.hp, self.extra, self.where, self.count, self.dimension)
        else:
            chosen, self.count = extend_basis(
                vectors, self.hp, self.extra, self.where, self.count, self.dimension, self.index
            )
        self.selected.extend(c for c, keep in zip(candidates, chosen) if keep)
        lowest = min(c[0] for c in new)
        self.floor = lowest if self.floor is None else min(self.floor, lowest)


def warm():
    hp = np.zeros((2, 1), np.uint64)
    groups = np.array([[0], [1]], np.int64)
    reduce_vector(np.ones(1, np.uint64), hp)
    group_columns(groups, hp, 20)
    valid_groups(groups, np.array([0, 1, 2], np.int64), np.array([0, 0], np.int64), 1)
    root_seeds([0, 1], np.array([0, 1, 2], np.int64), np.array([0, 0], np.int64), 1)
    extend_basis(np.ones((1, 1), np.uint64), hp, np.zeros((1, 1), np.uint64), np.full(2, -1, np.int64), 0, 1)
    rank_owned(np.ones((1, 1), np.uint64), 1)
    restricted_rank(np.array([0, 2], np.int64), np.array([0, 1], np.int64), hp)
    rows = np.ones((1, 1), np.uint64)
    _, index = basis_owned(rows, 2)
    expand_basis(rows, index)
    reduce_vector(np.ones(1, np.uint64), rows, index)
    group_columns(groups, rows, 20, index)
    restricted_rank(np.array([0, 2], np.int64), np.array([0, 1], np.int64), rows, index)
    extend_basis(np.ones((1, 1), np.uint64), rows, np.zeros((1, 1), np.uint64), np.full(2, -1, np.int64), 0, 1, index)
