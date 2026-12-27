"""Helpers of the copies search.

They write layout-5 certificate headers, reduce GF(2) rows held as Python integers, and compute with igraph the
Tanner-graph automorphisms (at most 16 generators), an X-Z duality and the qubit orbits.
"""

import igraph as ig
import numpy as np
from ..trees import sequence


def var(number):
    number = int(number)
    if number < 128:
        return bytes([number])
    return bytes([128 | (number & 127)]) + var(number >> 7)


def many(numbers):
    return sequence(np.ascontiguousarray(numbers, dtype=np.int32)).tobytes()


def counted(numbers):
    return var(len(numbers)) + many(numbers)


def head(nbits, nchecks, order=None, syms=(), dp=b"\0", classes=b"\0\0\0\0", extra=()):
    body = var(nbits) + var(nchecks)
    body += b"\0" if order is None else b"\1" + many(order)
    body += var(len(extra)) + b"".join(map(counted, extra))
    body += var(len(syms)) + b"".join(map(many, syms))
    body += dp + b"\0" + classes
    return b"FDLB\5" + len(body).to_bytes(4, "little") + body


def mask(support):
    value = 0
    for bit in support:
        value |= 1 << int(bit)
    return value


def reduce_row(value, pivots):
    while value:
        pivot = pivots[value.bit_length() - 1]
        if not pivot:
            break
        value ^= pivot
    return value


def extend(value, pivots):
    value = reduce_row(value, pivots)
    if value:
        pivots[value.bit_length() - 1] = value
    return value


def echelon(rows, nbits):
    pivots = [0] * nbits
    for row in rows:
        extend(row, pivots)
    return pivots


def symmetries(checks, stabs, want_dual=True):
    nbits = checks.shape[1]
    rows, cols = np.nonzero(np.concatenate((checks, stabs)))
    colors = [0] * nbits + [1] * len(checks) + [2] * len(stabs)
    graph = ig.Graph(n=len(colors), edges=list(zip(cols.tolist(), (rows + nbits).tolist())))
    dual = None
    if want_dual and len(checks) == len(stabs):
        swapped = [0] * nbits + [2] * len(checks) + [1] * len(stabs)
        matched, perm, _ = graph.isomorphic_bliss(graph, color1=colors, color2=swapped, return_mapping_12=True)
        if matched:
            dual = perm[:nbits]
    syms = []
    for perm in graph.automorphism_group(color=colors):
        image = perm[:nbits]
        if any(index != other for index, other in enumerate(image)):
            syms.append(image)
            if len(syms) == 16:
                break
    return dual, syms


def orbits(order, syms):
    orblist = []
    seen = set()
    for bit in order:
        if bit in seen:
            continue
        seen.add(bit)
        orbit = [bit]
        for point in orbit:
            for sym in syms:
                other = sym[point]
                if other not in seen:
                    orbit.append(other)
                    seen.add(other)
        orblist.append(orbit)
    return orblist
