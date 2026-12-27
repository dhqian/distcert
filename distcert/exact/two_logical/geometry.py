"""Tanner-graph structure for the two_logical search.

blocks adds extra checks: sums of two or more rows from a small group of strongly overlapping rows whose sum again
has the row weight. symmetry finds Tanner-graph automorphisms (with checks coloured by their 4-cycle counts) and an
X-Z duality with igraph, layout orders the qubits orbit by orbit, and header writes a layout-5 certificate header.
"""

import igraph as ig
import numpy as np
from numba import njit
from ..binary import low, pop


def words(matrix):
    width = (matrix.shape[1] + 63) // 64
    buf = np.zeros((matrix.shape[0], width * 8), np.uint8)
    pack = np.packbits(matrix, axis=1, bitorder="little")
    buf[:, : pack.shape[1]] = pack
    return buf.view(np.uint64)


@njit(cache=True, no_cfunc_wrapper=True)
def overlap(cols, count):
    hit = np.zeros((count, count), np.uint8)
    for rows in cols:
        for pos, row in enumerate(rows):
            if row < 0:
                break
            for prev in range(pos):
                hit[rows[prev], row] += 1
    return hit


@njit(cache=True, no_cfunc_wrapper=True)
def matches(packed, group, desired):
    total = 1 << len(group)
    work = np.zeros((total, packed.shape[1]), np.uint64)
    result = np.empty(total, np.int32)
    count = 0
    for code in range(1, total):
        prev = code & (code - 1)
        rid = group[low(code)]
        cost = 0
        for part in range(packed.shape[1]):
            work[code, part] = packed[rid, part] ^ work[prev, part]
            cost += pop(work[code, part])
        if cost == desired and prev:
            result[count] = code
            count += 1
    return result[:count]


def blocks(mat):
    count, size = mat.shape
    raw = [[idx] for idx in range(count)]
    weights = mat.sum(1)
    if not count or weights.max() != weights.min() or not 6 <= weights[0] <= 14 or mat.sum(0).min() > 2:
        return mat, raw
    if count * count > 4_000_000:
        return mat, raw
    hit = overlap(adjacent(mat.T), count)
    graph = ig.Graph(count, list(zip(*np.where(hit == weights[0] // 3))))
    packed = words(mat)
    desired = int(weights[0])
    masks = [int.from_bytes(row.tobytes(), "little") for row in packed]
    found = set(masks)
    extra = []
    total = 0
    for comp in graph.connected_components():
        if not 3 <= len(comp) <= 11:
            continue
        for code in matches(packed, np.array(comp, np.int32), desired).tolist():
            mask = 0
            src = []
            while code:
                idx = comp[(code & -code).bit_length() - 1]
                mask ^= masks[idx]
                src.append(idx)
                code &= code - 1
            if mask in found or len(extra) == count or total + len(src) > 4 * count:
                continue
            extra.append(np.bitwise_xor.reduce(mat[src], axis=0))
            found.add(mask)
            raw.append(src)
            total += len(src)
    return (np.vstack([mat, extra]) if extra else mat), raw


def symmetry(left, right):
    size = left.shape[1]
    rid, bit = np.nonzero(np.vstack((left, right)))
    graph = ig.Graph(size + len(left) + len(right), list(zip(bit, rid + size)))
    if len(left) * len(left) + len(right) * len(right) <= 4_000_000:

        def coloring(matrix):
            hit = overlap(adjacent(matrix.T), len(matrix)).astype(np.int32)
            cycles = (hit * (hit - 1)) // 2
            return np.minimum(cycles.sum(0) + cycles.sum(1), 30000).astype(int).tolist()

        leftcolor = [2 * value + 1 for value in coloring(left)]
        rightcolor = [2 * value + 2 for value in coloring(right)]
    else:
        leftcolor = [1] * len(left)
        rightcolor = [2] * len(right)
    colors = [0] * size + leftcolor + rightcolor
    generators = []
    for mapping in graph.automorphism_group(color=colors):
        if any(idx != mapping[idx] for idx in range(size)):
            generators.append(mapping[:size])
            if len(generators) == 128:
                break
    dual = None
    if len(left) == len(right):
        swapped = [0] * size + [value + 1 for value in leftcolor] + [value - 1 for value in rightcolor]
        ok, perm, _ = graph.isomorphic_bliss(graph, color1=colors, color2=swapped, return_mapping_12=True)
        if ok:
            dual = perm[:size]
    return generators, dual


@njit(cache=True, no_cfunc_wrapper=True)
def peel(cols, rows, members, lengths, start):
    size = len(cols)
    order = np.empty(size, np.int32)
    offset = np.empty(len(lengths) + 1, np.int32)
    offset[0] = 0
    active = np.zeros(size, np.int32)
    price = np.zeros(len(lengths), np.float64)
    remain = (rows >= 0).sum(1)
    for group in range(len(lengths)):
        for pos in range(lengths[group]):
            bit = members[group, pos]
            active[bit] = group
            for rid in cols[bit]:
                if rid < 0:
                    break
                price[group] += 1.0 / remain[rid]
    for step in range(len(lengths)):
        group = start if step == 0 and start >= 0 else np.argmax(price)
        for pos in range(lengths[group]):
            bit = members[group, pos]
            order[offset[step] + pos] = bit
            for rid in cols[bit]:
                if rid < 0:
                    break
                remain[rid] -= 1
                width = remain[rid]
                if width:
                    for peer in rows[rid]:
                        if peer < 0:
                            break
                        price[active[peer]] += 1.0 / (width * (width + 1))
        price[group] = -1e30
        offset[step + 1] = offset[step] + lengths[group]
    return order, offset


@njit(cache=True, no_cfunc_wrapper=True)
def adjacent(matrix):
    width = 0
    for row in matrix:
        width = max(width, np.int64(row.sum()))
    array = np.full((len(matrix), width), -1, np.int32)
    for rid in range(len(matrix)):
        pos = 0
        for bit in range(matrix.shape[1]):
            if matrix[rid, bit]:
                array[rid, pos] = bit
                pos += 1
    return array


def layout(mat, generators, first=-1):
    size = mat.shape[1]
    links = [(idx, peer) for perm in generators for idx, peer in enumerate(perm) if idx != peer]
    groups = ig.Graph(size, links).connected_components()
    lengths = np.array(groups.sizes(), np.int32)
    members = np.zeros((len(groups), lengths.max()), np.int32)
    for idx, group in enumerate(groups):
        members[idx, : len(group)] = group
    return peel(adjacent(mat.T), adjacent(mat), members, lengths, first)


def vint(*nums):
    buf = bytearray()
    for num in nums:
        num = int(num)
        while num >= 128:
            buf.append((num & 127) | 128)
            num >>= 7
        buf.append(num)
    return buf


def header(size, count, sources, order, generators):
    buf = vint(size, count, 1, *order, len(sources) - count)
    for src in sources[count:]:
        buf.extend(vint(len(src), *src))
    buf.extend(vint(len(generators)))
    for perm in generators:
        buf.extend(vint(*perm))
    buf.extend(bytes(6))
    return b"FDLB\x05" + len(buf).to_bytes(4, "little") + buf
