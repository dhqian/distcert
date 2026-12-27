"""Distance of self-dual CSS codes whose checks form a hierarchy of nested blocks.

The checks are grouped by weight, and each check of one weight must be covered by disjoint intersections with at
least three checks of the next smaller weight. From this hierarchy prove builds, for every logical class, d disjoint
representatives; it submits the lightest one as the witness and certifies d with SPLIT_CLASS and one CLOSE_PACK per
class.
"""

import numpy as np
from numba import njit
from .binary import pack, popcount, support, trailing
from .kit.fiber_algebra import basis_owned, extend_basis, rank_owned
from .kit.encoding import number, vector, put


def split(row, selected, children):
    if not children:
        return [selected, row ^ selected]
    width = len(children[0][1])
    result = [0] * (2 * width)
    for component, versions in children:
        part = selected & component
        if part and part != component:
            return None
        offset = 0 if part else width
        for index, version in enumerate(versions, offset):
            result[index] |= version
    return result


@njit(cache=True, no_cfunc_wrapper=True)
def intersections(left, right):
    result = np.empty((len(left), len(right)), np.int32)
    for index in range(len(left)):
        for other in range(len(right)):
            count = 0
            for slot in range(left.shape[1]):
                count += popcount(left[index, slot] & right[other, slot])
            result[index, other] = count
    return result


def hierarchy(packed):
    rows = [int.from_bytes(row.tobytes(), "little") for row in packed]
    levels = {}
    for index, row in enumerate(rows):
        levels.setdefault(row.bit_count(), []).append(index)
    weights = sorted(levels)
    if len(weights) < 2 or len(weights) > 8 or weights[0] < 2:
        return None
    previous = levels[weights[0]]
    below = {index: [] for index in previous}
    for weight in weights[1:]:
        current = {}
        overlaps = intersections(packed[levels[weight]], packed[previous])
        for index, values in zip(levels[weight], overlaps):
            row = rows[index]
            peak = int(values.max())
            if not peak or weight % peak or weight // peak < 3:
                return None
            active = 0
            used = 0
            parts = []
            for position in np.flatnonzero(values == peak):
                child = previous[position]
                other, children = rows[child], below[child]
                segment = other & row
                if used & other:
                    return None
                versions = split(other, segment, children)
                if versions is None:
                    return None
                parts.append((segment, versions))
                used |= other
                active |= segment
            if active != row:
                return None
            current[index] = parts
        below = current
        previous = levels[weight]
    return below


@njit(cache=True, no_cfunc_wrapper=True)
def encode(words, distance, buffer):
    pos = 0
    size = len(words) // distance
    for section in range(2):
        pos = put(buffer, pos, size if section == 0 else len(words))
        for index in range(0, len(words), distance if section == 0 else 1):
            if section:
                pos = put(buffer, pos, index // distance + 1)
            count = 0
            for block in words[index]:
                while block:
                    count += 1
                    block &= block - np.uint64(1)
            pos = put(buffer, pos, count)
            for slot, block in enumerate(words[index]):
                while block:
                    pos = put(buffer, pos, slot * 64 + trailing(block))
                    block &= block - np.uint64(1)
    return pos


def certificate(size, count, classes, distance):
    width = (size + 63) // 64
    raw = b"".join(row.to_bytes(8 * width, "little") for group in classes for row in group)
    words = np.frombuffer(raw, np.uint64).reshape(-1, width)
    limit = (size + 3 * distance + 1) * len(classes) * 10 + 32
    buf = np.empty(limit, np.uint8)
    end = encode(words, distance, buf)
    payload = number(size) + number(count) + bytes(5) + buf[:end].tobytes() + bytes(2)
    body = b"".join(
        b"\x20" + vector(range(start, start + distance)) for start in range(count, count + len(words), distance)
    )
    return (
        b"FDLB\5" + len(payload).to_bytes(4, "little") + payload + b"\1" + number(distance - 1) + b"\x14" + body + b"\2"
    )


def prove(hx, hz, session):
    size = hz.shape[1]
    rows, other = pack(hz), pack(hx)
    pivots = rows.copy()
    rank, index = basis_owned(pivots, size)
    dimension = size - 2 * rank
    if dimension <= 0 or dimension * size > 1 << 22:
        return False
    if rank_owned(np.vstack((rows, other)), size) != rank or rank_owned(other, size) != rank:
        return False
    top = hierarchy(rows)
    if not top:
        return False
    candidates = []
    for children in top.values():
        for segment, _ in children[1:]:
            representative = children[0][0] | segment
            candidates.append((representative, children))
    width = rows.shape[1]
    raw = b"".join(rep.to_bytes(8 * width, "little") for rep, _ in candidates)
    vectors = np.frombuffer(raw, np.uint64).reshape(-1, width).copy()
    chosen, count = extend_basis(
        vectors, pivots, np.empty((dimension, width), np.uint64), np.full(size, -1, np.int64), 0, dimension, index
    )
    if count != dimension or np.any(intersections(vectors[chosen], rows) & 1):
        return False
    classes = [split(0, rep, children) for (rep, children), keep in zip(candidates, chosen) if keep]
    distance = len(classes[0])
    witness = min((group[0] for group in classes), key=int.bit_count)
    if witness.bit_count() != distance:
        return False
    session.duality(list(range(size)))
    session.submit("X", support(witness))
    session.proof("X", certificate(size, len(hz), classes, distance))
    return True


def warmup():
    encode(np.frombuffer(bytes(8), np.uint64).reshape(1, 1), 1, np.empty(64, np.uint8))
    single = np.zeros((1, 1), np.uint64)
    intersections(single, single)
