"""Libraries of light logical operators for the class terms of class_split.

folded searches the folded codes of cyclic groups of symmetries that act freely on the qubits, series samples
information sets under heat-diffusion orders, and descend lightens candidates by a tabu walk that adds stabilizers.
collect groups the operators by logical class, picks a basis of the classes, and fills one Bucket per class with
symmetry images chosen to spread evenly over the qubits (balanced). book packs the library into the tables of the
search.
"""

import numpy as np
from numba import njit
from .linear import light, multiple, sparse, shorten


class Bucket:
    def __init__(self):
        self.batches = []
        self.size = 0

    def add(self, batch):
        if len(batch):
            self.batches.append(batch)
            self.size += len(batch)

    def __len__(self):
        return self.size

    def first(self):
        return self.batches[0][0]


@njit(cache=True, no_cfunc_wrapper=True)
def collapse(rows, fibers):
    ptr, ids = rows
    back = np.empty(fibers.size, np.int64)
    for idx in range(fibers.shape[0]):
        for pos in range(fibers.shape[1]):
            back[fibers[idx, pos]] = pos
    current = np.zeros(fibers.shape[1], np.uint8)
    flat = np.empty_like(ids)
    offset = np.empty_like(ptr)
    offset[0] = 0
    length = 0
    for row in range(len(ptr) - 1):
        for pos in range(ptr[row], ptr[row + 1]):
            current[back[ids[pos]]] ^= 1
        for pos in range(ptr[row], ptr[row + 1]):
            col = back[ids[pos]]
            if current[col]:
                current[col] = 0
                flat[length] = col
                length += 1
        offset[row + 1] = length
    return offset, flat[:length]


def group_images(generators, size):
    group = [np.arange(size)]
    seen = {0}
    for perm in group:
        for gen in generators:
            if gen[perm[0]] not in seen:
                image = gen[perm]
                seen.add(image[0])
                group.append(image)
    return np.stack(group)


def folded(main, side, group, limit):
    seen = set()
    for perm in group[main.rng.permutation(len(group))]:
        cycle = [group[0]]
        image = perm
        while image[0] != 0 and len(cycle) <= limit:
            cycle.append(image)
            image = perm[image]
        if len(cycle) == 1 or len(cycle) > limit or not np.array_equal(image, group[0]):
            continue
        key = tuple(sorted(col[0] for col in cycle))
        if key in seen:
            continue
        seen.add(key)
        maps = np.stack(cycle)
        fibers = maps[:, maps.min(axis=0) == group[0]]
        if fibers.size != main.size:
            continue
        tags = np.bitwise_xor.reduce(side.tags[fibers], axis=0)
        if not tags.any():
            continue
        csr = collapse(main.csr, np.ascontiguousarray(fibers))
        support = light(csr, main.rng.permutation(len(tags)), tags, len(tags))
        if len(support):
            yield shorten(side.csr, fibers[:, support].ravel(), main.size)


@njit(cache=True, no_cfunc_wrapper=True)
def descend(rows, cols, support, price, random, size, wait):
    ptr, ids = rows
    start, linked = cols
    state = np.zeros(size, np.uint8)
    state[support] = 1
    change = np.zeros(len(ptr) - 1, np.int32)
    value = 0
    for col in range(size):
        value += price[col] * int(state[col])
        delta = price[col] * (1 - 2 * int(state[col]))
        for offset in range(start[col], start[col + 1]):
            change[linked[offset]] += delta
    minimum = value + wait
    optimum = state.copy()
    for row in range(len(change)):
        change[row] = np.int32(65536 * change[row] + row)
    expired = np.full((len(random), 16), -1, np.int32)
    for turn in range(len(random)):
        for row in expired[turn]:
            if row < 0:
                break
            change[row] -= 1 << 29
        cheapest = change.min()
        if cheapest > 1 << 28:
            break
        pivot = cheapest & 65535
        value += cheapest >> 16
        deadline = turn + random[turn]
        if deadline < len(random):
            for index in range(16):
                if expired[deadline, index] < 0:
                    expired[deadline, index] = pivot
                    break
        change[pivot] += 1 << 29
        for pos in range(ptr[pivot], ptr[pivot + 1]):
            col = ids[pos]
            state[col] ^= 1
            delta = price[col] * (2 - 4 * int(state[col]))
            for offset in range(start[col], start[col + 1]):
                change[linked[offset]] += delta << 16
        if value <= minimum:
            minimum = value
            optimum[:] = state
    return shorten(rows, np.flatnonzero(optimum), size)


def series(main, side, group, ctx, sector, attempts):
    limit = 0
    rng = main.rng
    while limit < attempts:
        seeds = rng.integers(main.size, size=rng.integers(1, 8))
        order = (side if limit % 2 else main).order(seeds, rng.integers(3, 27), limit % 4 > 1)
        if len(group) * 2 == main.size and limit % 3:
            boost = np.zeros(main.size, np.int64)
            boost[group[:, 0]] = (limit % 3) * 2 - 3
            order = order[np.argsort(np.arange(main.size) + boost[order] * rng.integers(1, main.size))]
        results = multiple(main.csr, order, side.tags, 2048, 3)
        limit += 1
        for trial in results:
            if len(trial) > len(results[0]) + 36:
                continue
            result = shorten(side.csr, trial, main.size)
            ctx.submit_if_better(sector, result)
            yield result


@njit(cache=True, no_cfunc_wrapper=True)
def translated(vector, fields):
    result = np.zeros(fields.shape[1], np.uint64)
    for col in vector:
        for pos in range(len(result)):
            result[pos] ^= fields[col, pos]
    return result


@njit(cache=True, no_cfunc_wrapper=True)
def incidence(group, vector, images, size):
    counts = np.zeros(size, np.float64)
    for col in vector:
        for idx in images:
            counts[group[col, idx]] += 1.0
    return counts / len(images)


@njit(cache=True, no_cfunc_wrapper=True)
def expand(maps, vector, batch):
    result = np.empty((len(batch), len(vector)), np.int32)
    for pos, col in enumerate(vector):
        for row, idx in enumerate(batch):
            result[row, pos] = maps[col, idx]
    return result


def balanced(options, size, limit, maps, strength=5.0, power=12.0):
    coverage = np.array([incidence(maps, vector, batch, size) for vector, batch in options])
    key = np.einsum("i,ij->j", np.sqrt(np.arange(len(coverage)) + 1.0), coverage)
    _, columns, repeat = np.unique(key, return_index=True, return_counts=True)
    coverage = np.ascontiguousarray(coverage[:, columns])
    penalty = np.exp(strength * (coverage.max(axis=1) - coverage.min(axis=1)))
    live = np.ones(len(options), bool)
    usage = np.zeros(len(columns))
    total = 0
    while total < limit and live.any():
        mean = np.dot(usage, repeat) / size
        priority = repeat * np.minimum(4.0, (usage + 0.1) / (mean + 0.1)) ** power
        cost = np.einsum("ij,j->i", coverage, priority) * penalty
        cost[~live] = np.inf
        winner = cost.argmin()
        live[winner] = False
        usage += coverage[winner]
        vector, batch = options[winner]
        total += len(batch)
        yield expand(maps, vector, batch)


def collect(check, stab, generators, ctx, sector, attempts, variants, per_class):
    size = check.size
    dimension = check.dim + stab.dim - size
    group = group_images(generators, size)
    seen = set()
    options = {}
    costs = {}
    memo = {}

    def add(vector):
        if not len(vector):
            return
        identity = int(np.bitwise_xor.reduce(check.tags[vector]))
        if identity not in memo:
            labels_now = translated(vector, labels)
            memo[identity] = [(int(tag), np.flatnonzero(labels_now == tag)) for tag in np.unique(labels_now)]
        keys = translated(vector, hashes)
        key = int(keys.min())
        if key in seen:
            return
        seen.add(key)
        for tag, selected in memo[identity]:
            indices = (
                selected
                if np.count_nonzero(keys == key) == 1
                else selected[np.unique(keys[selected], return_index=True)[1]]
            )
            options.setdefault(tag, []).append((vector, indices))
            costs[tag] = costs.get(tag, 0.0) + len(indices) * 1.28 ** (-len(vector))

    keys64 = check.rng.bit_generator.random_raw(size)
    maps = np.ascontiguousarray(group.T, dtype=np.int32)
    hashes = keys64[maps]
    labels = check.tags[maps]
    for vector in folded(stab, check, group, 9):
        ctx.submit_if_better(sector, vector)
        add(vector)
    columns = sparse(check.matrix.T)
    inside = np.zeros(size, dtype=np.int64)
    inside[group[:, 0]] = 1
    for vector in series(stab, check, group, ctx, sector, attempts):
        add(vector)
        for turn in range(variants):
            price = check.rng.integers(95, 106, size=size)
            if turn % 3:
                price += (2 * inside - 1) * (10 if inside[vector].sum() * 2 > len(vector) else -10)
            trial = descend(check.csr, columns, vector, price, check.rng.integers(6, 15, size=120), size, 300)
            ctx.submit_if_better(sector, trial)
            add(trial)
    basis = []
    span = {0}
    for identity in sorted(options, key=costs.get, reverse=True):
        if identity not in span:
            span |= {label ^ identity for label in span}
            basis.append(identity)
            if len(basis) == dimension:
                break
    if len(basis) < dimension:
        return []
    library = []
    for rank, identity in enumerate(basis):
        cap = (2**22) // dimension
        limit = (per_class * (3 * dimension - 2 * rank)) // (2 * dimension)
        bucket = Bucket()
        for entry in balanced(options[identity], size, limit, maps):
            take = min(limit - len(bucket), cap // entry.shape[1], len(entry))
            bucket.add(entry[:take])
            cap -= take * entry.shape[1]
            if take < len(entry):
                break
        if not bucket:
            return []
        library.append(bucket)
    return library


@njit(cache=True, no_cfunc_wrapper=True)
def transpose(size, ptr, ids, groups):
    maximum = np.max(groups[1:] - groups[:-1])
    incidence = np.zeros((len(groups) - 1, size, (maximum + 63) // 64), np.uint64)
    for label in range(len(groups) - 1):
        for term in range(groups[label], groups[label + 1]):
            index = term - groups[label]
            for offset in range(ptr[term], ptr[term + 1]):
                incidence[label, ids[offset], index >> 6] |= np.uint64(1) << np.uint64(index & 63)
    return incidence


def book(size, library):
    if not library:
        library = [Bucket()]
        library[0].add(np.array([[0]], np.int32))
        active = 0
    else:
        active = len(library)
    terms = [batch for group in library for batch in group.batches]
    ptr = np.cumsum(
        np.concatenate([np.zeros(1, np.int64)] + [np.full(len(batch), batch.shape[1], np.int64) for batch in terms])
    )
    ids = np.concatenate([batch.ravel() for batch in terms]).astype(np.uint16)
    groups = np.cumsum([0] + list(map(len, library)), dtype=np.int64)
    incidence = transpose(size, ptr, ids, groups)
    return active, groups, ptr, ids, incidence
