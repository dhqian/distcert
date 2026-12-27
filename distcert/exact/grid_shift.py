"""Search for a symmetry of the code: a qubit permutation that maps X checks onto X checks and Z checks onto Z checks.

It applies to codes whose columns of maximal degree form a grid of components of the X and of the Z checks. Colour
refinement rooted at the qubits of one grid cell proposes a permutation of that cell, which is extended to all checks
and qubits and verified. The proof search uses the result as a generator for symmetry branching.
"""

import sys

import numpy as np
from numba import njit
from numba.extending import register_jitable


_MAX_SIZE = 1 << 18
_MAX_EDGES = 1 << 20


@register_jitable
def _unpack(position, stride, reciprocal):
    # position < 2**31, so the fixed-point quotient is at most one short.
    major = (position * reciprocal) >> 32
    major += position - major * stride >= stride
    return major, position - major * stride


@njit(cache=True)
def _read(flat, height, width, by_column):
    positions = np.empty(min(flat.size, 128 * height, _MAX_EDGES), np.int32)
    count = 0
    end = flat.size // 8 * 8
    words = flat[:end].view(np.uint64)
    for block in range(words.size):
        word = words[block]
        if word != 0:
            if word & np.uint64(0xFEFEFEFEFEFEFEFE):
                return None
            while word:
                if count == positions.size:
                    return None
                # Every byte is 0 or 1. Multiplying the lowest set bit by 0x0001020304050607 puts its byte index
                # in the top byte.
                first = word & -word
                digit = (first * np.uint64(0x0001020304050607)) >> np.uint64(56)
                positions[count] = block * 8 + digit
                count += 1
                word ^= first
    for offset in range(end, flat.size):
        if flat[offset]:
            if count == positions.size or flat[offset] != 1:
                return None
            positions[count] = offset
            count += 1

    ptr = np.zeros(height + 1, np.int32)
    bits = np.empty(count, np.int32)
    if by_column:
        reciprocal = (1 << 32) // height
        columns = np.empty(count, np.int32)
        for index in range(count):
            column, row = _unpack(positions[index], height, reciprocal)
            positions[index] = row
            columns[index] = column
            ptr[row] += 1
        for row in range(1, height):
            ptr[row] += ptr[row - 1]
        ptr[height] = count
        for index in range(count - 1, -1, -1):
            row = positions[index]
            ptr[row] -= 1
            bits[ptr[row]] = columns[index]
    else:
        reciprocal = (1 << 32) // width
        for index in range(count):
            row, column = _unpack(positions[index], width, reciprocal)
            ptr[row + 1] += 1
            bits[index] = column
        for row in range(height):
            ptr[row + 1] += ptr[row]
    return ptr, bits


@register_jitable
def _root(parent, node):
    while node != parent[node]:
        parent[node] = parent[parent[node]]
        node = parent[node]
    return node


@register_jitable
def _components(ptr, bits, start, stop, size):
    parent = np.arange(size, dtype=np.int32)
    for row in range(start, stop):
        if ptr[row] == ptr[row + 1]:
            continue
        root = _root(parent, bits[ptr[row]])
        for offset in range(ptr[row] + 1, ptr[row + 1]):
            parent[_root(parent, bits[offset])] = root
    labels = np.full(size, -1, np.int32)
    groups = 0
    for node in range(size):
        root = _root(parent, node)
        if labels[root] == -1:
            labels[root] = groups
            groups += 1
        labels[node] = labels[root]
    return groups, labels


@register_jitable
def _mix(value):
    value = np.uint64(value) * np.uint64(0x9E3779B97F4A7C15)
    value ^= value >> np.uint64(29)
    value *= np.uint64(0xD6E8FEB86659FD93)
    return value ^ (value >> np.uint64(32))


@register_jitable
def _grid(size, xptr, xbits, zptr, zbits):
    xdeg = np.zeros(size, np.int32)
    zdeg = np.zeros(size, np.int32)
    for bit in xbits:
        xdeg[bit] += 1
    for bit in zbits:
        zdeg[bit] += 1
    xmax = xdeg.max()
    zmax = zdeg.max()
    ids = np.full(size, -1, np.int32)
    peaks = 0
    for bit in range(size):
        if (xdeg[bit] == xmax) != (zdeg[bit] == zmax):
            return None
        if xdeg[bit] == xmax:
            ids[bit] = peaks
            peaks += 1
    if peaks < 8 or peaks == size:
        return None

    cut = xptr.size - 1
    rows = cut + zptr.size - 1
    ptr = np.empty(rows + 1, np.int32)
    bits = np.empty(peaks * (int(xmax) + int(zmax)), np.int32)
    tags = np.empty(rows, np.uint64)
    ptr[0] = 0
    pos = 0
    for base, source, columns in ((0, xptr, xbits), (cut, zptr, zbits)):
        for row in range(source.size - 1):
            weight = source[row + 1] - source[row]
            tags[base + row] = _mix(2 * weight + 1 + (base != 0))
            for offset in range(source[row], source[row + 1]):
                peak = ids[columns[offset]]
                if peak >= 0:
                    bits[pos] = peak
                    pos += 1
            ptr[base + row + 1] = pos

    nx, xpart = _components(ptr, bits, 0, cut, peaks)
    nz, zpart = _components(ptr, bits, cut, rows, peaks)
    if min(nx, nz) < 2 or peaks % (nx * nz):
        return None
    width = peaks // (nx * nz)
    if not 2 <= width <= 512:
        return None
    counts = np.zeros(nx * nz, np.int32)
    cell = np.empty(width, np.int32)
    colors = np.empty(peaks, np.uint64)
    for peak in range(peaks):
        index = xpart[peak] * nz + zpart[peak]
        if counts[index] >= width:
            return None
        if index == 0:
            cell[counts[index]] = peak
        colors[peak] = _mix(index + 1)
        counts[index] += 1
    return ptr, bits, tags, colors, cell, xpart


@register_jitable
def _slice(grid, cut):
    ptr, bits, tags, colors, cell, xpart = grid
    part = np.empty(cut, np.int32)
    pos = 0
    for row in range(cut):
        if ptr[row] < ptr[row + 1] and xpart[bits[ptr[row]]] == 0:
            part[pos] = row
            pos += 1
    return part[:pos]


@register_jitable
def _decorate(grid, size, xptr, xbits, zptr, zbits):
    """Add to each row tag the component of the row in the graph of rows that share non-peak columns, to separate rows
    that meet the same peak columns.
    """
    _, _, tags, _, _, _ = grid
    cut = xptr.size - 1
    for base, ptr, bits in ((0, xptr, xbits), (cut, zptr, zbits)):
        degrees = np.zeros(size, np.int32)
        for bit in bits:
            degrees[bit] += 1
        peak = degrees.max()
        first = np.full(size, -1, np.int32)
        parent = np.arange(ptr.size - 1, dtype=np.int32)
        for row in range(ptr.size - 1):
            for offset in range(ptr[row], ptr[row + 1]):
                bit = bits[offset]
                if degrees[bit] == peak:
                    continue
                if first[bit] == -1:
                    first[bit] = row
                else:
                    parent[_root(parent, first[bit])] = row
        for row in range(ptr.size - 1):
            tags[base + row] += _mix(_root(parent, row) + 1)


@register_jitable
def _rooted(grid, part, index):
    ptr, bits, tags, colors, cell, _ = grid
    rows = tags[part]
    points = colors.copy()
    points[cell[index]] = 0
    for step in range(4):
        for local, row in enumerate(part):
            value = rows[local]
            for offset in range(ptr[row], ptr[row + 1]):
                value += points[bits[offset]]
            rows[local] = _mix(value)
        for local, row in enumerate(part):
            for offset in range(ptr[row], ptr[row + 1]):
                points[bits[offset]] += rows[local]
        for point in range(points.size):
            points[point] = _mix(points[point])
    return points[cell]


@register_jitable
def _extend(grid, shift):
    ptr, bits, tags, colors, cell, _ = grid
    source = tags.copy()
    target = tags.copy()
    before = colors.copy()
    after = colors.copy()
    for index in range(cell.size):
        token = _mix(colors.size + 1 + index)
        before[cell[index]] = token
        after[cell[shift[index]]] = token
    for step in range(3):
        for row in range(tags.size):
            left = source[row]
            right = target[row]
            for offset in range(ptr[row], ptr[row + 1]):
                bit = bits[offset]
                left += before[bit]
                right += after[bit]
            source[row] = _mix(left)
            target[row] = _mix(right)
        if step == 2:
            break
        for row in range(tags.size):
            for offset in range(ptr[row], ptr[row + 1]):
                bit = bits[offset]
                before[bit] += source[row]
                after[bit] += target[row]
        for point in range(colors.size):
            before[point] = _mix(before[point])
            after[point] = _mix(after[point])
    return source, target


@register_jitable
def _pair(source, target):
    """Match every source key with an unused equal target key and return image with target[image[i]] == source[i], or
    None. Equal keys are matched in index order, so the result is only a proposal that must be verified.
    """
    length = source.size
    capacity = 1
    while capacity < 2 * length:
        capacity *= 2
    head = np.full(capacity, -1, np.int32)
    link = np.empty(length, np.int32)
    image = np.empty(length, np.int32)
    mask = np.uint64(capacity - 1)
    for index in range(length - 1, -1, -1):
        slot = target[index] & mask
        link[index] = head[slot]
        head[slot] = index
    for index in range(length):
        slot = source[index] & mask
        match = head[slot]
        previous = -1
        while match != -1 and target[match] != source[index]:
            previous = match
            match = link[match]
        if match == -1:
            return None
        if previous == -1:
            head[slot] = link[match]
        else:
            link[previous] = link[match]
        image[index] = match
    return image


@register_jitable
def _period(shift):
    point = shift[0]
    length = 1
    while point != 0:
        point = shift[point]
        length += 1
    return length


@register_jitable
def _choose(grid, part):
    """Choose a permutation of the first cell that moves its point 0, preferring a long cycle through point 0.

    Each candidate pairs the fingerprints rooted at point 0 with those rooted at a point outside the current cycle, and
    its compositions with powers of the current choice may give a longer cycle. At most 8 candidates are tried; the
    result is the identity if none fits.
    """
    original = _rooted(grid, part, 0)
    width = original.size
    best = np.arange(width, dtype=np.int32)
    seen = np.zeros(width, np.uint8)
    period = 1
    tries = 0
    for index in range(1, width):
        if seen[index]:
            continue
        other = _rooted(grid, part, index)
        tries += 1
        trial = _pair(original, other)
        if trial is not None and trial[0] == index:
            current = trial
            longest = period
            selected = best
            for power in range(period):
                length = _period(current)
                if length > longest:
                    selected = current
                    longest = length
                    if length == width:
                        return selected
                current = best[current]
            period = longest
            best = selected
            point = best[0]
            while point != 0:
                seen[point] = 1
                point = best[point]
        if tries == 8:
            break
    return best


@register_jitable
def _valid(size, ptr, bits):
    if ptr[0] != 0 or ptr[-1] != bits.size:
        return False
    for row in range(ptr.size - 1):
        if ptr[row] > ptr[row + 1]:
            return False
    for bit in bits:
        if bit < 0 or bit >= size:
            return False
    return True


@register_jitable
def _bijective(image):
    seen = np.zeros(image.size, np.uint8)
    for item in image:
        if item < 0 or item >= image.size or seen[item]:
            return False
        seen[item] = 1
    return True


@register_jitable
def _verify(ptr, bits, rows, image):
    if not _bijective(rows):
        return False
    marked = np.zeros(image.size, np.uint8)
    for row in range(rows.size):
        other = rows[row]
        if ptr[row + 1] - ptr[row] != ptr[other + 1] - ptr[other]:
            return False
        for offset in range(ptr[row], ptr[row + 1]):
            marked[image[bits[offset]]] = 1
        for offset in range(ptr[other], ptr[other + 1]):
            bit = bits[offset]
            if not marked[bit]:
                return False
            marked[bit] = 0
    return True


@register_jitable
def _lift(size, xptr, xbits, zptr, zbits, source, target):
    cut = xptr.size - 1
    xrows = _pair(source[:cut], target[:cut])
    zrows = _pair(source[cut:], target[cut:])
    if xrows is None or zrows is None:
        return None
    before = np.zeros(size, np.uint64)
    after = np.zeros(size, np.uint64)
    for base, ptr, bits, rows in ((0, xptr, xbits, xrows), (cut, zptr, zbits, zrows)):
        for row in range(rows.size):
            old = _mix(row + base + 1)
            new = _mix(rows[row] + base + 1)
            for offset in range(ptr[row], ptr[row + 1]):
                bit = bits[offset]
                before[bit] += new
                after[bit] += old
    image = _pair(before, after)
    if image is None or not _bijective(image):
        return None
    moved = 0
    for bit in range(size):
        moved += image[bit] != bit
    if moved * 2 <= size:
        return None
    if not _verify(xptr, xbits, xrows, image) or not _verify(zptr, zbits, zrows, image):
        return None
    return image


@njit(cache=True)
def _search(size, xptr, xbits, zptr, zbits):
    if not _valid(size, xptr, xbits) or not _valid(size, zptr, zbits):
        return None
    grid = _grid(size, xptr, xbits, zptr, zbits)
    if grid is None:
        return None
    part = _slice(grid, xptr.size - 1)
    for attempt in range(2):
        if attempt:
            _decorate(grid, size, xptr, xbits, zptr, zbits)
        shift = _choose(grid, part)
        if shift[0]:
            rows, target = _extend(grid, shift)
            image = _lift(size, xptr, xbits, zptr, zbits, rows, target)
            if image is not None:
                return image
    return None


def _adjacency(matrix):
    height, width = matrix.shape
    if not 0 < height <= _MAX_SIZE or matrix.size >= 1 << 31 or matrix.dtype != np.uint8:
        return None
    by_column = bool(matrix.flags.f_contiguous)
    flat = np.require(matrix.ravel(order="F" if by_column else "C"), requirements="CW")
    return _read(flat, height, width, by_column)


def find(hx, hz, *, min_row_weight=8):
    """Return a verified symmetry as img[q] for the binary uint8 matrices hx and hz, or None."""
    if sys.byteorder != "little" or hx.ndim != 2 or hz.ndim != 2 or hx.shape[1] != hz.shape[1]:
        return None
    size = hx.shape[1]
    if not 0 < size <= _MAX_SIZE:
        return None
    sample = hx[:16]
    if min_row_weight and np.count_nonzero(sample) < min_row_weight * len(sample):
        return None
    left = _adjacency(hx)
    if left is None:
        return None
    right = _adjacency(hz)
    if right is None:
        return None
    return _search(size, *left, *right)


def from_csr(size, xptr, xbits, zptr, zbits):
    """As find, from the row CSR arrays (zero-based row pointers and column indices) of hx and hz."""
    if not 0 < size <= _MAX_SIZE:
        return None
    arrays = []
    for array, limit in ((xptr, _MAX_SIZE + 1), (xbits, _MAX_EDGES), (zptr, _MAX_SIZE + 1), (zbits, _MAX_EDGES)):
        array = np.asarray(array)
        if array.ndim != 1 or not 0 < array.size <= limit or array.dtype.kind not in "iu":
            return None
        if array.itemsize >= 4 and array.dtype != np.int32:
            if array.min() < 0 or array.max() > _MAX_EDGES:
                return None
        arrays.append(np.require(array, dtype=np.int32, requirements="CW"))
    return _search(int(size), *arrays)


def warmup(ctx=None):
    """Compile the kernels used by find and from_csr."""
    toy = np.eye(4, dtype=np.uint8)
    find(toy, toy.T, min_row_weight=0)
