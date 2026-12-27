"""Block structure of the paired-blocks proof.

`components` groups the checks into blocks (connected groups of checks that share at least three qubits) and accepts
the matrix only if every qubit lies in exactly two blocks and the block graph is bipartite. `prepare` declares light
sums of checks within each block, and selected sums of two such terms across a shared qubit, as extra checks, finds
light sums of rows of G for CLOSE_STAB, and builds the qubit order and the tables used by `search` and `packing`.
"""

import numpy as np
import igraph as ig
from numba import njit
from .basis import low, pop, layout, neighbors


@njit(cache=True, no_cfunc_wrapper=True)
def common(ptr, rows, count):
    shared = np.zeros((count, count), np.int32)
    for col in range(len(ptr) - 1):
        for first in range(ptr[col], ptr[col + 1]):
            for second in range(first + 1, ptr[col + 1]):
                shared[rows[first], rows[second]] += 1
    return shared


@njit(cache=True, no_cfunc_wrapper=True)
def bipartite(incidence):
    count, width = incidence.shape
    first = np.full(width, -1, np.int64)
    seen = np.zeros(width, np.int64)
    adjacent = np.zeros(count, np.int64)
    for vertex in range(count):
        degree = 0
        for col in range(width):
            if not incidence[vertex, col]:
                continue
            degree += 1
            seen[col] += 1
            other = first[col]
            if other < 0:
                first[col] = vertex
            else:
                adjacent[vertex] |= 1 << other
                adjacent[other] |= 1 << vertex
        if degree > 60:
            return False
    if np.any(seen != 2):
        return False
    color = np.zeros(count, np.int64)
    for root in range(count):
        if color[root]:
            continue
        color[root] = 1
        pending = 1 << root
        while pending:
            vertex = low(pending)
            pending &= pending - 1
            neighbors = adjacent[vertex]
            while neighbors:
                other = low(neighbors)
                neighbors &= neighbors - 1
                if color[other] == color[vertex]:
                    return False
                if not color[other]:
                    color[other] = -color[vertex]
                    pending |= 1 << other
    return True


def components(mat):
    if not len(mat) or mat.sum(1).max() > 60 or len(mat) > 640:
        return None
    links = np.transpose(np.nonzero(common(*neighbors(mat.T), len(mat)) >= 3))
    blocks = list(ig.Graph(len(mat), links.tolist()).connected_components())
    if not 2 <= len(blocks) <= 63 or any(not 3 <= len(block) <= 10 for block in blocks):
        return None
    incidence = np.array([mat[block].max(0) for block in blocks])
    if not bipartite(incidence):
        return None
    return blocks


@njit(cache=True, no_cfunc_wrapper=True)
def catalog(mat, starts, rows, short_only):
    count = len(starts) - 1
    width = mat.shape[1]
    selected = np.zeros((40 * count, width), np.uint8)
    codes = np.zeros((len(selected), 11), np.int64)
    degrees = np.zeros(count, np.int64)
    masks = np.zeros((count, 40), np.int64)
    columns = np.zeros((count, width), np.int64)
    positions = np.empty(60, np.int64)
    words = np.zeros(1024, np.int64)
    weights = np.empty(1024, np.int64)
    used = 0
    for vertex in range(count):
        start = starts[vertex]
        size = starts[vertex + 1] - start
        for index in range(size):
            words[1 << index] = 0
        length = 0
        for col in range(width):
            label = 0
            for index in range(size):
                if mat[rows[start + index], col]:
                    label |= 1 << index
                    words[1 << index] |= 1 << length
            if label:
                columns[vertex, col] = label
                positions[length] = col
                length += 1
        minimum = 61
        for mask in range(1, 1 << size):
            words[mask] = words[mask & (mask - 1)] ^ words[mask & -mask]
            weights[mask] = pop(words[mask])
            minimum = min(minimum, weights[mask])
        if not minimum:
            return None
        pivots = np.zeros(size, np.int64)
        rank = 0
        end = minimum if short_only else (minimum * 4) // 3
        slot = 0
        for weight in range(minimum, end + 1):
            for mask in range(1, 1 << size):
                if weights[mask] != weight:
                    continue
                if weight == minimum:
                    if slot == 16:
                        return None
                    degrees[vertex] += 1
                    rest = mask
                    while rest:
                        pivot = low(rest)
                        if not pivots[pivot]:
                            pivots[pivot] = rest
                            rank += 1
                            break
                        rest ^= pivots[pivot]
                elif slot >= degrees[vertex] + 24:
                    break
                masks[vertex, slot] = mask
                slot += 1
                support = words[mask]
                while support:
                    selected[used, positions[low(support)]] = 1
                    support &= support - 1
                rest = mask
                while rest:
                    codes[used, 0] += 1
                    codes[used, codes[used, 0]] = rows[start + low(rest)]
                    rest &= rest - 1
                used += 1
        if rank != size:
            return None
    return selected[:used], codes[:used], masks, degrees, columns


def expand(mat, blocks, short_only):
    starts = np.r_[0, np.cumsum(list(map(len, blocks)))]
    return catalog(np.ascontiguousarray(mat), starts, np.concatenate(blocks), short_only)


@njit(cache=True, no_cfunc_wrapper=True)
def endpoint_data(incidence, cols, masked, degrees, masks, ids, refsizes, stride):
    count, width = incidence.shape
    ends = np.zeros((width, 2), np.int64)
    links = np.zeros((count * 64, 6), np.int64)
    bases = np.zeros(count, np.int64)
    single = np.zeros((count, 1024), np.int64)
    odd = np.zeros((count, 1024), np.int64)
    small = np.zeros(count, np.int64)
    terms = np.zeros((count * 64, 3), np.int64)
    hits = np.zeros(count * 64, np.int64)
    next_row = 0
    duplicate = False
    for vertex in range(count):
        size = 0
        small[vertex] = (1 << degrees[vertex]) - 1
        for col in range(width):
            if not incidence[vertex, col]:
                continue
            edge = vertex * 64 + size
            links[edge, 0] = col
            side = 1 if ends[col, 0] else 0
            ends[col, side] = edge + 1
            label = cols[vertex, col]
            links[edge, 1] = label
            if single[vertex, label]:
                duplicate = True
            single[vertex, label] |= 1 << size
            for slot in range(40):
                if not masks[vertex, slot]:
                    break
                if masked[next_row + slot, col]:
                    terms[vertex * 64 + slot, 0] |= 1 << size
                    hits[edge] |= 1 << slot
            bases[vertex] |= 1 << size
            size += stride
        for slot in range(40):
            mask = masks[vertex, slot]
            if not mask:
                break
            for label in range(1, 1024):
                odd[vertex, label] |= (pop(mask & label) & 1) << slot
            terms[vertex * 64 + slot, 1] = ids[next_row]
            terms[vertex * 64 + slot, 2] = refsizes[next_row]
            next_row += 1
    ends -= 1
    for col in range(width):
        for side in range(2):
            edge = ends[col, side]
            other = ends[col, 1 - side]
            links[edge, 2] = other >> 6
            links[edge, 3] = 1 << (other & 63)
    for edge in range(len(links)):
        for sibling in range(edge & -64, (edge & -64) + 64):
            if links[sibling, 2] == links[edge, 2]:
                links[edge, 5] |= 1 << (sibling & 63)
    return ends, links, bases, single, odd, small, terms, hits, duplicate


@njit(cache=True, no_cfunc_wrapper=True)
def combine(links):
    count = len(links) // 64
    combined = np.zeros(count, np.int64)
    for base in range(0, len(links), 64):
        for edge in range(base, base + 64):
            combined[links[edge, 2]] |= links[edge, 3]
        cursor = base
        for other in range(count):
            if combined[other]:
                links[cursor, 1] |= other << 10
                links[cursor, 4] = combined[other]
                cursor += 1
                combined[other] = 0
        links[base, 1] |= (cursor - base) << 16


@njit(cache=True, no_cfunc_wrapper=True)
def join(ends, links, terms, small, hits, budget, capacity):
    choices = np.zeros((len(links), 16), np.int32)
    index = np.zeros((len(small) * 16, len(small) * 16), np.int32)
    pairs = np.zeros((capacity + 1, 6), np.int64)
    candidates = np.empty((256 * len(ends), 3), np.int64)
    total = 0
    for col in range(len(ends)):
        left, right = ends[col, 0], ends[col, 1]
        first = hits[left] & small[left >> 6]
        second = hits[right] & small[right >> 6]
        flen, slen = pop(first), pop(second)
        for shift in range(min(flen, slen)):
            for step in range(max(flen, slen)):
                aval = first
                bval = second
                for unused in range((step + shift) % flen):
                    aval &= aval - 1
                for unused in range(step % slen):
                    bval &= bval - 1
                src = (left & -64) + low(aval)
                dst = (right & -64) + low(bval)
                cost = terms[src, 2] + terms[dst, 2]
                candidates[total, 0] = src
                candidates[total, 1] = dst
                candidates[total, 2] = shift * 20 + cost
                total += 1
    length = 0
    for rank in range(1, 321):
        if budget < 2 or length == capacity:
            break
        for serial in range(total):
            if candidates[serial, 2] != rank:
                continue
            src, dst = candidates[serial, 0], candidates[serial, 1]
            cost = terms[src, 2] + terms[dst, 2]
            left = (src >> 6) * 16 + (src & 63)
            right = (dst >> 6) * 16 + (dst & 63)
            if index[left, right] or budget < cost:
                continue
            budget -= cost
            length += 1
            index[left, right] = length
            index[right, left] = -length
            pairs[length, 0] = terms[src, 1]
            pairs[length, 1] = terms[dst, 1]
            mask = terms[src, 0]
            while mask:
                edge = (src & -64) + low(mask)
                mask &= mask - 1
                if links[edge, 2] == dst >> 6 and links[edge, 3] & terms[dst, 0]:
                    choices[edge, src & 63] |= 1 << (dst & 63)
                    choices[links[edge, 2] * 64 + low(links[edge, 3]), dst & 63] |= 1 << (src & 63)
                    pairs[length, 2] |= 1 << (edge & 63)
                    pairs[length, 3] |= links[edge, 3]
            for side in range(2):
                row = src if side == 0 else dst
                other = dst if side == 0 else src
                remaining = terms[row, 0] & ~pairs[length, 2 + side]
                while remaining:
                    edge = (row & -64) + low(remaining)
                    remaining &= remaining - 1
                    if links[edge, 2] == other >> 6:
                        pairs[length, 5 - side] |= links[edge, 3]
            if length == capacity or budget < 2:
                break
    return choices, index, pairs[: length + 1]


@njit(cache=True, no_cfunc_wrapper=True)
def compact(links, terms, choices, index, pairs):
    length = 0
    for edge in range(len(links)):
        for donor in range(16):
            length += pop(choices[edge, donor])
    routes = np.zeros((4, max(length + 3, len(pairs))), np.int64)
    cursor = 0
    for edge in range(len(links)):
        vertex = edge >> 6
        other = links[edge, 2]
        for donor in range(16):
            options = choices[edge, donor]
            choices[edge, donor] |= cursor << 16
            while options:
                dest = low(options)
                options &= options - 1
                pair = index[vertex * 16 + donor, other * 16 + dest]
                routes[0, cursor] = terms[other * 64 + dest, 0] & ~pairs[abs(pair), 3 if pair > 0 else 2]
                routes[1, cursor] = pairs[abs(pair), 2 if pair > 0 else 3]
                routes[2, cursor] = pairs[abs(pair), 4 if pair > 0 else 5]
                routes[3, cursor] = abs(pair)
                cursor += 1
    return routes


def make_stabs(mat, codes, order):
    ordered = mat[:, order]
    ptr, cols = neighbors(ordered)
    indptr, rows = neighbors(ordered.T)
    return ptr, cols, indptr, rows, codes


@njit(cache=True, no_cfunc_wrapper=True)
def references(count, refs):
    ids = np.empty(len(refs), np.int64)
    pool = np.zeros((count + len(refs), 11), np.int64)
    for row in range(count):
        pool[row, 0] = 1
        pool[row, 1] = row
    end = count
    budget = 128 * count
    for index in range(len(refs)):
        if refs[index, 0] == 1:
            ids[index] = refs[index, 1]
        else:
            ids[index] = end
            budget -= refs[index, 0]
            pool[end] = refs[index]
            end += 1
    return ids, pool[:end], budget


@njit(cache=True, no_cfunc_wrapper=True)
def declaration(count, pool, pairs):
    stream = np.empty(1 + 192 * count, np.int64)
    stream[0] = len(pool) - count + len(pairs) - 1
    cursor = 1
    for row in range(count, len(pool)):
        for index in range(pool[row, 0] + 1):
            stream[cursor] = pool[row, index]
            cursor += 1
    for pair in range(1, len(pairs)):
        stream[cursor] = pool[pairs[pair, 0], 0] + pool[pairs[pair, 1], 0]
        cursor += 1
        for side in range(2):
            row = pairs[pair, side]
            for index in range(1, pool[row, 0] + 1):
                stream[cursor] = pool[row, index]
                cursor += 1
    return stream[:cursor]


def prepare(check, stab, blocks, labels, augmented, strategy=None):
    data = expand(check, blocks, False)
    if data is None:
        return None
    short, refs, masks, degrees, cols = data
    gblocks = components(stab)
    gdata = expand(stab, gblocks, True) if gblocks else None
    if gdata is None:
        return None
    strong, grefs = gdata[:2]
    incidence = (cols != 0).astype(np.uint8)
    simple = incidence.sum(1).max() <= 30 and len(short) == degrees.sum()
    if simple:
        simple = bool((np.triu(incidence @ incidence.T, 1) <= 1).all())
    basis = short if simple else check
    order, cuts = layout(labels, basis, labels.max() + 1 > len(blocks) * 2)
    previous = order
    if strategy is not None:
        order, cuts = strategy(order, cuts, basis, strong)
    cuts = (cuts, np.argsort(order)[previous])
    ids, pool, budget = references(len(check), refs)
    capacity = 65 * len(check) - len(pool)
    if min(budget, capacity) < 0:
        return None
    field = endpoint_data(
        incidence[:, order], cols[:, order], short[:, order], degrees, masks, ids, refs[:, 0], 2 if simple else 1
    )
    ends, links, bases, single, odd, small, terms, hits, duplicate = field
    choices, index, pairs = join(ends, links, terms, small, hits, budget if augmented else 0, capacity)
    offset = len(pool) - 1
    extras = declaration(len(check), pool, pairs)
    choices = choices.astype(np.int64)
    if not simple:
        pairs = compact(links, terms, choices, index, pairs)
    combine(links)
    topo = ends, links, bases, single, odd, small, terms[:, :2].copy(), hits, choices, index, pairs, offset
    return order, cuts, extras, topo, make_stabs(strong, grefs, order), simple
