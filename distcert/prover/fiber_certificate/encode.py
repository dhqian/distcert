"""Encoding of the fiber certificates. header() writes a layout-3 header, or a layout-5 header with the class rows,
the projections and the projection terms; projected_level() writes a level that splits by SPLIT_CLASS and closes every
class by CLOSE_PROJ."""

import struct
import numpy as np
from numba import njit
from ..front.header_fast import put
from .gf2 import support


def uint(out, v):
    v = int(v)
    while v >= 128:
        out.append((v & 127) | 128)
        v >>= 7
    out.append(v)


@njit(cache=True)
def encode_values(values):
    out = np.empty(5 * values.size, np.uint8)
    pos = 0
    for value in values:
        pos = put(out, pos, value)
    return out[:pos]


def vector_values(out, v):
    qs = support(v)
    out.append(len(qs))
    out.extend(qs)


def header(n, m, syms=(), classes=(), projections=(), terms=()):
    layout = 5 if classes else 3
    values = [n, m, 0, 0, len(syms)]
    for g in syms:
        values.extend(g)
    values.append(0)
    if layout == 5:
        values.extend((0, len(classes)))
        for v in classes:
            vector_values(values, v)
        values.extend((0, len(projections)))
        for pd in projections:
            values.append(len(pd["groups"]))
            for group in pd["groups"]:
                values.append(len(group))
                values.extend(group)
            values.append(len(pd["checks"]))
            for v in pd["checks"]:
                vector_values(values, v)
        values.append(len(terms))
        for p, cls, D, y in terms:
            values.extend((p, cls, D))
            vector_values(values, y)
    out = encode_values(np.asarray(values, dtype=np.int64)).tobytes()
    return b"FDLB" + bytes([layout]) + struct.pack("<I", len(out)) + out


def projected_level(W, terms):
    out = bytearray([1])
    uint(out, W)
    out.append(0x14)
    for p in range(terms):
        out.append(0x28)
        uint(out, p)
    out.append(2)
    return out
