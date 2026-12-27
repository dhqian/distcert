"""Search for an X<->Z duality that is an involution of the qubits and pairs every X check with a Z check.

It applies to codes whose columns of maximal degree form a square grid of components of the X and of the Z checks.
For each candidate fixed point, colour refinement on the checks and these columns proposes the pairing of checks and
the involution of the qubits, which are then verified check by check. The result is None when no duality is found.
"""

import numpy as np
from numba import njit
from numba.cpython.unsafe.numbers import trailing_zeros

_INDEX_MAX = np.iinfo(np.int32).max
_MAX_GROUPS = 16


@njit(cache=True)
def _unpack(words, height, width, count, by_column):
    starts = np.zeros(height + 1, np.int32)
    indices = np.empty(count, np.int32)
    row_ids = np.empty(count if by_column else 0, np.int32)
    stride = np.uint32(height if by_column else width)
    offset = 0
    for block in range(words.size):
        bits = words[block]
        while bits:
            position = np.uint32(block * 64 + trailing_zeros(bits))
            major = position // stride
            minor = position - major * stride
            if by_column:
                starts[minor + 1] += 1
                indices[offset] = major
                row_ids[offset] = minor
            else:
                starts[major + 1] += 1
                indices[offset] = minor
            offset += 1
            bits &= bits - np.uint64(1)
    for row in range(height):
        starts[row + 1] += starts[row]
    if by_column:
        cursor = starts.copy()
        ordered = np.empty_like(indices)
        for entry in range(count):
            row = row_ids[entry]
            ordered[cursor[row]] = indices[entry]
            cursor[row] += 1
        indices = ordered
    return starts, indices


def row_csr(matrix):
    """Row CSR arrays (indptr, indices) of a binary uint8 matrix, zero-based, sorted and int32."""
    if matrix.ndim != 2 or matrix.dtype != np.uint8 or matrix.size > _INDEX_MAX:
        raise ValueError("expected a uint8 matrix with int32 offsets")
    by_column = matrix.flags.f_contiguous and not matrix.flags.c_contiguous
    flat = matrix.ravel(order="F" if by_column else "C")
    packed = np.packbits(flat, bitorder="little")
    packed.resize((packed.size + 7) // 8 * 8, refcheck=False)
    words = packed.view("<u8")
    count = int(np.bitwise_count(words).sum(dtype=np.int32))
    return _unpack(words, *matrix.shape, count, by_column)


@njit(cache=True)
def _degrees(width, starts, indices):
    if starts[0] != 0 or starts[-1] != indices.size:
        return None
    degrees = np.zeros(width, np.int32)
    last_row = np.full(width, -1, np.int32)
    for row in range(starts.size - 1):
        if starts[row + 1] <= starts[row] or starts[row + 1] > indices.size:
            return None
        for offset in range(starts[row], starts[row + 1]):
            bit = indices[offset]
            if bit < 0 or bit >= width or last_row[bit] == row:
                return None
            last_row[bit] = row
            degrees[bit] += 1
    return degrees


@njit(cache=True)
def _root(parent, bit):
    while parent[bit] != bit:
        parent[bit] = parent[parent[bit]]
        bit = parent[bit]
    return bit


@njit(cache=True)
def _components(heavy_id, starts, indices, incident, side):
    """Label the components of the peak columns joined by the rows of one side, and store the rows at each peak column
    in that side's half of incident. Return None if a row has no peak column or the number of components is not between
    2 and _MAX_GROUPS.
    """
    count, both = incident.shape
    parent = np.arange(count, dtype=np.int32)
    cursor = np.full(count, side * (both // 2), np.int32)
    base = side * (starts.size - 1)
    for row in range(starts.size - 1):
        first = -1
        for offset in range(starts[row], starts[row + 1]):
            bit = heavy_id[indices[offset]]
            if bit >= 0:
                incident[bit, cursor[bit]] = row + base
                cursor[bit] += 1
                if first == -1:
                    first = _root(parent, bit)
                else:
                    parent[_root(parent, bit)] = first
        if first == -1:
            return None
    labels = np.full(count, -1, np.int32)
    groups = 0
    for bit in range(count):
        root = _root(parent, bit)
        if labels[root] == -1:
            labels[root] = groups
            groups += 1
        labels[bit] = labels[root]
    if groups < 2 or groups > _MAX_GROUPS:
        return None
    return labels


@njit(cache=True)
def _anchors(heavy_id, x_rows, z_rows, incident):
    """Check that the X and Z components of the peak columns form a square grid of equal nonempty cells, and return one
    peak column per cell of the first X component as candidate fixed points.
    """
    xlabels = _components(heavy_id, *x_rows, incident, 0)
    zlabels = _components(heavy_id, *z_rows, incident, 1)
    if xlabels is None or zlabels is None or xlabels.max() != zlabels.max():
        return None
    side = xlabels.max() + 1
    sizes = np.zeros((side, side), np.int32)
    anchors = np.empty(side, np.int32)
    for bit in range(incident.shape[0]):
        xcell = xlabels[bit]
        zcell = zlabels[bit]
        sizes[xcell, zcell] += 1
        if xcell == 0:
            anchors[zcell] = bit
    if sizes.min() == 0 or sizes.min() != sizes.max():
        return None
    return anchors


@njit(cache=True)
def _mix(value):
    value ^= value >> np.uint64(30)
    value *= np.uint64(0xBF58476D1CE4E5B9)
    value ^= value >> np.uint64(27)
    value *= np.uint64(0x94D049BB133111EB)
    return value ^ (value >> np.uint64(31))


@njit(cache=True)
def _refine(incident, rows, updated):
    """One round of colour refinement between the peak columns and the rows of both sides, which are not told apart.
    Return whether the row colours XOR to zero, which holds when they come in equal pairs, as a valid pairing requires.
    """
    updated[:] = rows
    for bit in range(incident.shape[0]):
        value = np.uint64(0)
        for edge in range(incident.shape[1]):
            value += rows[incident[bit, edge]]
        value = _mix(value)
        for edge in range(incident.shape[1]):
            updated[incident[bit, edge]] += value
    balance = np.uint64(0)
    for row in range(rows.size):
        rows[row] = _mix(updated[row])
        balance ^= rows[row]
    return balance == 0


@njit(cache=True)
def _color_bits(colors, rows, starts, indices, base):
    for row in range(starts.size - 1):
        value = rows[row + base]
        for offset in range(starts[row], starts[row + 1]):
            colors[indices[offset]] += value


@njit(cache=True)
def _pairs(colors):
    """Pair vertices of equal colour: a colour shared by two vertices gives a swap, a unique colour a fixed point.
    Return the partner of every vertex, or None if a colour occurs more than twice.
    """
    size = 1
    while size < 2 * colors.size:
        size *= 2
    slots = np.full(size, -1, np.int32)
    partner = np.arange(colors.size, dtype=np.int32)
    for vertex in range(colors.size):
        slot = np.int64(colors[vertex] & np.uint64(size - 1))
        while slots[slot] != -1 and colors[slots[slot]] != colors[vertex]:
            slot = (slot + 1) & (size - 1)
        previous = slots[slot]
        if previous < 0:
            slots[slot] = vertex
        elif partner[previous] == previous:
            partner[previous] = vertex
            partner[vertex] = previous
        else:
            return None
    return partner


@njit(cache=True)
def _verified(image, mates, x_rows, z_rows):
    """Check that the qubit map and the row pairing are involutions and that the image of every X row is its paired Z
    row. As both maps are involutions, every Z row then also maps onto its paired X row.
    """
    xptr, xbits = x_rows
    zptr, zbits = z_rows
    height = xptr.size - 1
    for bit in range(image.size):
        partner = image[bit]
        if partner < 0 or partner >= image.size or image[partner] != bit:
            return False
    seen = np.full(image.size, -1, np.int32)
    for row in range(height):
        partner = mates[row]
        if partner < height or partner >= 2 * height or mates[partner] != row:
            return False
        target = partner - height
        if xptr[row + 1] - xptr[row] != zptr[target + 1] - zptr[target]:
            return False
        for offset in range(xptr[row], xptr[row + 1]):
            seen[image[xbits[offset]]] = row
        for offset in range(zptr[target], zptr[target + 1]):
            if seen[zbits[offset]] != row:
                return False
    return True


@njit(cache=True)
def _attempt(width, anchor, incident, x_rows, z_rows):
    height = x_rows[0].size - 1
    rows = np.empty(2 * height, np.uint64)
    for row in range(height):
        rows[row] = _mix(np.uint64(x_rows[0][row + 1] - x_rows[0][row]))
        rows[row + height] = _mix(np.uint64(z_rows[0][row + 1] - z_rows[0][row]))
    for row in incident[anchor]:
        rows[row] ^= np.uint64(0x9E3779B97F4A7C15)
    updated = np.empty_like(rows)
    for step in range(4):
        if not _refine(incident, rows, updated):
            return None
        if step >= 1:
            mates = _pairs(rows)
            if mates is not None:
                colors = np.zeros(width, np.uint64)
                _color_bits(colors, rows, *x_rows, 0)
                _color_bits(colors, rows, *z_rows, height)
                image = _pairs(colors)
                if image is not None and _verified(image, mates, x_rows, z_rows):
                    return image
                return None
    return None


@njit(cache=True)
def _search(width, x_rows, z_rows):
    xdegrees = _degrees(width, *x_rows)
    zdegrees = _degrees(width, *z_rows)
    if xdegrees is None or zdegrees is None:
        return None
    peak = xdegrees.max()
    if peak != zdegrees.max() or xdegrees.min() == peak:
        return None
    heavy_id = np.full(width, -1, np.int32)
    count = 0
    for bit in range(width):
        if (xdegrees[bit] == peak) != (zdegrees[bit] == peak):
            return None
        if xdegrees[bit] == peak:
            heavy_id[bit] = count
            count += 1
    incident = np.empty((count, 2 * peak), np.int32)
    anchors = _anchors(heavy_id, x_rows, z_rows, incident)
    if anchors is not None:
        for anchor in anchors:
            result = _attempt(width, anchor, incident, x_rows, z_rows)
            if result is not None:
                return result
    return None


def find_from_csr(width, x_rows, z_rows):
    """Search from the row CSR pairs (indptr, indices) of Hx and Hz. Return the qubit images as int32, or None."""
    if not isinstance(width, (int, np.integer)) or not 0 < width <= _INDEX_MAX:
        return None
    if len(x_rows) != 2 or len(z_rows) != 2:
        return None
    if any(not isinstance(vec, np.ndarray) or vec.ndim != 1 for vec in (*x_rows, *z_rows)):
        return None
    if len(x_rows[0]) != len(z_rows[0]) or len(x_rows[0]) <= 1:
        return None
    if len(x_rows[1]) != len(z_rows[1]) or len(x_rows[1]) < 10 * (len(x_rows[0]) - 1):
        return None
    arrays = []
    for vector in (*x_rows, *z_rows):
        if vector.dtype not in (np.int32, np.int64) or vector.size > _INDEX_MAX:
            return None
        if vector.dtype == np.int64 and (vector.min() < 0 or vector.max() > _INDEX_MAX):
            return None
        arrays.append(np.require(vector, dtype=np.int32, requirements=["C", "W", "A", "E"]))
    return _search(int(width), tuple(arrays[:2]), tuple(arrays[2:]))


def find_duality(Hx, Hz):
    """Return a verified duality of Hx and Hz as int32 qubit images, or None."""
    if Hx.shape != Hz.shape or Hx.ndim != 2 or not Hx.size:
        return None
    if Hx.dtype != np.uint8 or Hz.dtype != np.uint8:
        return None
    if Hx.size > _INDEX_MAX or np.count_nonzero(Hx[:16]) < 8 * min(16, len(Hx)):
        return None
    return find_from_csr(Hx.shape[1], row_csr(Hx), row_csr(Hz))


def warmup(ctx=None):
    """Compile the kernels with the argument types that find_duality and find_from_csr use."""
    sample = np.ones((3, 11), dtype=np.uint8)
    find_duality(sample, sample.T.copy().T)
