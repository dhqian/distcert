"""Fast search for code automorphisms by colour refinement, used by the runner in place of the full symmetry
discovery for large or structured codes. paint() refines hash colours of the qubits over the rows of H and G,
optionally after singling out one qubit; match() reads off the permutation between two discrete colourings, and
preserves() tests that a permutation maps the rows of a matrix onto rows. fast_group() returns the permutations found
and the orbit labels they generate, or None."""

import numpy as np
from numba import njit
from .front.sparse.symmetry import orbit_generators


@njit(cache=True, inline="always")
def mix(value):
    value = (value ^ (value >> np.uint64(32))) * np.uint64(0xD6E8FEB86659FD93)
    return value ^ (value >> np.uint64(32))


@njit(cache=True)
def cross(data, extra):
    rows, qubits, columns, checks = data
    othercols, others = extra[2:4]
    visits = np.zeros(len(extra[0]), np.int64)
    output = np.empty(len(columns) - 1, np.uint64)
    offsets = np.zeros(len(rows), np.int64)
    paths = np.empty(len(others) * np.diff(columns).max(), np.int32)
    length = 0
    for row in range(len(rows) - 1):
        for idx in range(rows[row], rows[row + 1]):
            bit = qubits[idx]
            for slot in range(othercols[bit], othercols[bit + 1]):
                paths[length] = others[slot]
                length += 1
        offsets[row + 1] = length
    for bit in range(len(output)):
        total = 0
        epoch = bit * (length + 1)
        degree = columns[bit + 1] - columns[bit]
        for pos in range(columns[bit], columns[bit + 1]):
            row = checks[pos]
            for idx in range(offsets[row], offsets[row + 1]):
                end = paths[idx]
                count = max(visits[end] - epoch, 0)
                total += count
                visits[end] = epoch + count + 1
        for slot in range(othercols[bit], othercols[bit + 1]):
            count = visits[others[slot]] - epoch
            total -= degree * (count - degree) + degree * (degree - 1) // 2
        output[bit] = mix(np.uint64(total + 1))
    return output


@njit(cache=True)
def refine(colors, rows, qubits, scratch, salt):
    for row in range(len(rows) - 1):
        total = salt
        for pos in range(rows[row], rows[row + 1]):
            total += colors[qubits[pos]]
        label = mix(total)
        for pos in range(rows[row], rows[row + 1]):
            scratch[qubits[pos]] += label


@njit(cache=True)
def paint(rows, qubits, gens, bits, initial, start, iterations):
    colors = initial.copy()
    if start >= 0:
        colors[start] ^= np.uint64(0x83EAB2A551AB)
    scratch = np.empty_like(initial)
    for step in range(iterations):
        scratch[:] = 0
        refine(colors, rows, qubits, scratch, np.uint64(981723))
        refine(colors, gens, bits, scratch, np.uint64(2134501))
        for bit in range(len(initial)):
            colors[bit] = mix(scratch[bit] + np.uint64(11) * colors[bit])
    return colors


@njit(cache=True, inline="always")
def gather(bit, data, marks, queue, length, factor):
    rows, qubits, cols, indices = data
    for idx in range(cols[bit], cols[bit + 1]):
        item = indices[idx]
        for pos in range(rows[item], rows[item + 1]):
            other = qubits[pos]
            if marks[other] == 0:
                queue[length] = other
                length += 1
            marks[other] += factor
    return length


@njit(cache=True, inline="always")
def triangles(data, queue, length, marks, totals, active):
    rows, qubits, cols, indices = data
    count = 0
    for idx in range(length):
        other = queue[idx]
        for pos in range(cols[other], cols[other + 1]):
            row = indices[pos]
            if not totals[row]:
                active[count] = row
                count += 1
            totals[row] += marks[other]
    value = np.uint64(0)
    for idx in range(count):
        row = active[idx]
        if totals[row] not in (1, 65536):
            value += mix(np.uint64(totals[row]))
        totals[row] = 0
    return value


@njit(cache=True)
def neighborhoods(check, stab, full):
    size = len(check[2]) - 1
    marks = np.zeros(size, np.int64)
    queue = np.empty(size, np.int64)
    keys = np.empty(size, np.uint64)
    totals = np.zeros(max(len(check[0]), len(stab[0])), np.int64)
    active = np.empty_like(totals)
    for bit in range(size):
        length = gather(bit, check, marks, queue, 0, 1)
        length = gather(bit, stab, marks, queue, length, 65536)
        value = mix(np.uint64(marks[bit]))
        if full:
            value ^= triangles(check, queue, length, marks, totals, active)
            value ^= np.uint64(7) * triangles(stab, queue, length, marks, totals, active)
        for idx in range(length):
            other = queue[idx]
            value += mix(np.uint64(marks[other]))
            marks[other] = 0
        keys[bit] = value
    return keys


@njit(cache=True)
def match(colors, target):
    length = 4
    while length < len(colors) * 3:
        length *= 2
    slots = np.full(length, -1, np.int32)
    result = np.empty(len(colors), np.int64)
    seen = np.zeros(len(colors), np.uint8)
    for idx in range(len(colors)):
        pos = np.int64(colors[idx]) & (length - 1)
        while slots[pos] >= 0:
            if colors[slots[pos]] == colors[idx]:
                return result[:0]
            pos = (pos + 1) & (length - 1)
        slots[pos] = idx
    for idx in range(len(target)):
        pos = np.int64(target[idx]) & (length - 1)
        while slots[pos] >= 0 and colors[slots[pos]] != target[idx]:
            pos = (pos + 1) & (length - 1)
        bit = slots[pos]
        if bit < 0 or seen[bit]:
            return result[:0]
        result[bit] = idx
        seen[bit] = 1
    return result


@njit(cache=True)
def preserves(perm, data):
    rows, qubits, cols, indices = data
    marks = np.full(len(perm), -1, np.int32)
    for row in range(len(rows) - 1):
        size = rows[row + 1] - rows[row]
        if size == 0:
            continue
        for pos in range(rows[row], rows[row + 1]):
            marks[perm[qubits[pos]]] = row
        first = perm[qubits[rows[row]]]
        found = False
        for pos in range(cols[first], cols[first + 1]):
            other = indices[pos]
            if rows[other + 1] - rows[other] != size:
                continue
            found = True
            for offset in range(rows[other], rows[other + 1]):
                if marks[qubits[offset]] != row:
                    found = False
                    break
            if found:
                break
        if not found:
            return False
    return True


def component_match(colors, target):
    left = np.argsort(colors)
    right = np.argsort(target)
    sorted_keys = colors[left]
    if not np.array_equal(sorted_keys, target[right]):
        return ()
    single = np.r_[True, sorted_keys[1:] != sorted_keys[:-1], True]
    distinct = single[1:] & single[:-1]
    source = left[distinct]
    dest = right[distinct]
    result = np.arange(len(colors))
    result[dest] = source
    result[source] = dest
    if len(np.unique(result)) != len(result):
        return ()
    return result


def warm(check, stab):
    cross(check, stab)
    keys = neighborhoods(check, stab, False)
    labels = paint(*check[:2], *stab[:2], keys, 0, 3)
    match(labels, labels)
    preserves(np.arange(len(keys)), check)


def fast_group(check, stab, mixed=False):
    size = len(check[2]) - 1
    sparse = check[:2] + stab[:2]
    initial = cross(check, stab) if mixed else neighborhoods(check, stab, False)
    keys = paint(*sparse, initial, -1, 3)
    classes, counts = np.unique(keys, return_counts=True)
    if len(classes) == size:
        return [], np.arange(size)
    if mixed and len(classes) < 2:
        return None
    chosen = np.argmin(np.where(counts > 1, counts, size + 1))
    candidates = np.flatnonzero(keys == classes[chosen])
    root = int(candidates[0])
    partial = False
    for steps in (3, 5, 7):
        pattern = paint(*sparse, keys, root, steps)
        if len(match(pattern, pattern)):
            break
    else:
        _, sizes = np.unique(pattern, return_counts=True)
        if sizes.max() < size // 4 or np.sum(sizes == 1) < size // 8:
            return None
        partial = True
    syms = []
    labels = np.arange(size)
    pool = {int(pattern[root]): (root, pattern)}
    goal = max(4 * len(classes), len(candidates) // 12)
    for other in candidates[1:14]:
        if labels[root] == labels[other]:
            continue
        other_colors = paint(*sparse, keys, int(other), steps)
        signature = int(other_colors[other])
        if signature not in pool:
            pool[signature] = (other, other_colors)
            continue
        origin, pattern = pool[signature]
        if labels[origin] == labels[other]:
            continue
        perm = component_match(pattern, other_colors) if partial else match(pattern, other_colors)
        if len(perm) and preserves(perm, check) and preserves(perm, stab):
            syms.append(perm)
            _, labels = orbit_generators(np.stack(syms))
            group_count = np.count_nonzero(np.bincount(labels))
            if group_count == len(classes) or (partial and group_count <= len(pool)):
                break
    if not syms or group_count > (4 if partial else max(goal, len(classes) * len(pool) * 2)):
        return None
    return syms, labels
