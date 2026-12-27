"""Setup of the deg4_pairs search. prepare() checks the structure (column weight 4, two rows sharing at most one qubit),
orders the orbit groups greedily so that the rows of each group's first qubit have few common neighbours among the
remaining qubits, and builds the padded row and column tables, the layout-5 header whose extra checks are the six
pair sums at every qubit, and the root SPLIT_SYM record."""

import numpy as np

from ..front.header_fast import body
from ..header_encoding import vector


def few_triangles(orbits, cols, count):
    links = [0] * count
    for incident in cols.tolist():
        mask = sum(1 << row for row in incident)
        for row in incident:
            links[row] |= mask ^ (1 << row)
    remaining = [(part, cols[part[0]].tolist()) for part in orbits]
    result = []
    while remaining:

        def score(pair):
            rows = pair[1]
            return sum(
                (links[first] & links[second]).bit_count() for idx, first in enumerate(rows) for second in rows[:idx]
            )

        selected = min(range(len(remaining)), key=lambda idx: score(remaining[idx]))
        part, incident = remaining.pop(selected)
        result.append(part)
        for bit in part:
            adjacent = cols[bit].tolist()
            mask = sum(1 << row for row in adjacent)
            for row in adjacent:
                links[row] ^= mask ^ (1 << row)
    return result


def padded(ptr, entries):
    lengths = np.diff(ptr).astype(np.int32)
    result = np.full((len(lengths), max(1, int(lengths.max()))), np.iinfo(np.int32).max, np.int32)
    offsets = np.arange(len(entries)) - np.repeat(ptr[:-1], lengths)
    result[np.repeat(np.arange(len(lengths)), lengths), offsets] = entries
    return result, lengths


def prepare(check, stab, groups, syms):
    count, size = len(check[4]), len(check[2]) - 1
    if (
        count > 8 * 64
        or check[4].max() > 32
        or size * 6 > count * 64
        or not np.all(np.diff(check[2]) == 4)
        or len(syms) > 256
    ):
        return None
    cols = check[3].reshape(size, 4).astype(np.int32)
    orbits = few_triangles(groups, cols, count)
    order = np.concatenate(orbits).astype(np.int64)
    roots = np.cumsum([0] + list(map(len, orbits)), dtype=np.int32)
    cols = cols[order]
    high, low = np.tril_indices(4, -1)
    pairs = np.stack((cols[:, low].T, cols[:, high].T), axis=-1).reshape(-1, 2)
    tags = np.full((count, count), -1, np.int32)
    lower, higher = pairs.T
    tags[lower, higher] = tags[higher, lower] = np.arange(6 * size) + count
    if np.count_nonzero(tags >= 0) != 12 * size:
        return None
    where = ((tags - count) % size).astype(np.int16)
    rank = np.argsort(order)
    rows, widths = padded(check[0], rank[check[1]])
    rows.sort(axis=1)
    stabcols, stabdeg = padded(*stab[2:4])
    first = np.full(len(stab[4]), size, np.int32)
    np.minimum.at(first, stab[3], np.repeat(rank, stabdeg))
    graph = (rows, widths, cols, stabcols[order], stabdeg[order], stab[4].astype(np.int32), first, roots, tags, where)
    perms = np.array(syms, np.int64).reshape(len(syms), size)
    ptr = np.arange(len(pairs) + 1, dtype=np.int64) * 2
    payload = body(size, count, order, ptr, pairs.flatten().astype(np.int64), perms).tobytes() + bytes(6)
    head = b"FDLB\x05" + len(payload).to_bytes(4, "little") + payload
    split = b"\x13" + vector(range(len(syms)))
    return graph, order.astype(np.int32), head, split
