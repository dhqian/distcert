"""Reuse of subtree proofs in the rows8 search. correspond() finds blocks of the qubit order whose qubits and rows
correspond one to one to those of the first block of weight-3 qubits, reordering each block to match; remaps() turns
each correspondence into qubit and term index maps, and translate() rewrites a recorded subtree of SPLIT_CHECK,
SPLIT_QUBIT, CLOSE_PACK and CLOSE_LP records under these maps (it returns -1 on any other record)."""

import numpy as np
from numba import njit
from .layout import emit


def correspond(rows, cols, stab, gcols, order, limits):
    if cols.shape[1] != 6 or rows.shape[1] != 9 or len(limits) > 512 or stab.shape[1] != 9:
        return {}
    degree = cols[order, 0]
    border = int(np.sum(degree == 5))
    if not (np.all(degree[:border] == 5) and np.all(degree[border:] == 3)):
        return {}
    if not border or border == len(order) or not np.all(rows[:, 0] == 8) or not np.all(stab[:, 0] == 8):
        return {}
    low = order[border:]
    seeds = order[: limits[1]]
    if not np.all(gcols[seeds, 0] == gcols.shape[1] - 1):
        return {}
    marked = np.unique(gcols[seeds, 1:])
    count = len(marked)
    if not count or len(low) % count or len(low) <= count:
        return {}
    points = stab[marked, 1:].ravel()
    is_low = cols[points, 0] == 3
    if not np.array_equal(np.bincount(points[is_low], minlength=len(order)), cols[:, 0] == 3):
        return {}
    columns = np.empty(len(order), np.int32)
    columns[points[is_low]] = np.repeat(np.arange(count), 8)[is_low]
    bundle = np.unique(points[~is_low])
    if not np.all(np.bincount(cols[bundle, 1:].ravel(), minlength=len(rows)) == 1):
        return {}
    links = np.empty(len(rows), np.int32)
    links[cols[bundle, 1:].ravel()] = np.repeat(np.arange(len(bundle)), 5)
    src = np.flatnonzero((limits >= border) & (limits <= border + count))
    if len(src) < 2 or limits[src[0]] != border or limits[src[-1]] != border + count:
        return {}
    bits = low[:count].copy()
    origins = np.unique(cols[bits, 1:4])
    if len(origins) != len(bundle) or len(np.unique(links[origins])) != len(bundle):
        return {}
    if len(np.unique(columns[bits])) != count:
        return {}
    owner = np.full(len(order), -1, np.int32)
    owner[low] = np.arange(len(low)) // count
    cells = owner[rows[:, 1:]]
    if np.any(np.sum(cells >= 0, axis=1) != 5):
        return {}
    if np.any((cells >= 0) & (cells != cells.max(axis=1)[:, None])):
        return {}
    twins = {}
    for start in range(border + count, len(order), count):
        end = start + count
        ranks = np.flatnonzero((limits >= start) & (limits <= end))
        if len(ranks) != len(src) or limits[ranks[0]] != start or limits[ranks[-1]] != end:
            continue
        block = order[start:end]
        checks = np.unique(cols[block, 1:4])
        if len(checks) != len(bundle) or len(np.unique(links[checks])) != len(bundle):
            continue
        if len(np.unique(columns[block])) != count:
            continue
        mapping = np.argsort(columns[block])[columns[bits]]
        dest = block[mapping]
        orbit = np.repeat(np.arange(len(ranks) - 1), np.diff(limits[ranks]))
        mapped = orbit[mapping[:count]]
        if any(
            np.any(mapped[left:right] != mapped[left])
            for left, right in zip(limits[src[:-1]] - border, limits[src[1:]] - border)
        ):
            continue
        target = checks[np.argsort(links[checks])[links[origins]]]
        row_map = np.full(len(rows), -1, np.int32)
        row_map[origins] = target
        image = row_map[cols[bits, 1:4]]
        if not np.array_equal(np.sort(image, axis=1), np.sort(cols[dest, 1:4], axis=1)):
            continue
        cols[dest, 1:4] = image
        order[start:end] = dest
        limits[ranks] = limits[src] + start - border
        twins[int(ranks[0])] = (int(src[0]), len(src) - 1, bits, dest, origins, target)
    return twins


def remaps(twins, labels, base, terms, width):
    result = {}
    if not len(terms):
        return result
    for key, (master, count, bits, dest, origins, target) in twins.items():
        cols = np.full(width, -1, np.int32)
        rows = np.full(base + len(terms), -1, np.int32)
        cols[bits] = dest
        rows[origins] = target
        for left, right in ((1, 2), (1, 3), (2, 3)):
            rows[labels[bits, left, right]] = labels[dest, left, right]
        for gap in [*range(10), 15]:
            rows[base + 17 * origins + gap] = base + 17 * target + gap
        for index in range(count):
            result[key + index] = master + index, cols, rows
    return result


@njit(cache=True, inline="always")
def read(data, index):
    value = int(data[index])
    index += 1
    if value >= 128:
        value -= 128
        shift = 7
        while True:
            more = int(data[index])
            index += 1
            value += (more & 127) << shift
            if more < 128:
                break
            shift += 7
    return np.int64(value), index


@njit(cache=True, _nrt=False)
def translate(data, out, cols, rows):
    index = 0
    pos = 0
    while index < len(data):
        action = data[index]
        index += 1
        out[pos] = action
        pos += 1
        count = 1
        if action == 0x20 or action == 0x21:
            if action == 0x21:
                weight, index = read(data, index)
                pos = emit(out, pos, weight)
            count, index = read(data, index)
            pos = emit(out, pos, count)
        elif action != 0x10 and action != 0x12:
            return -1
        for slot in range(count):
            term, index = read(data, index)
            image = cols[term] if action == 0x12 else rows[term]
            if image < 0:
                return -1
            pos = emit(out, pos, image)
            if action == 0x21:
                weight, index = read(data, index)
                pos = emit(out, pos, weight)
    return pos
