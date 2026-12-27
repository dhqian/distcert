"""Relabelling of record streams. translate() maps the qubit of SPLIT_QUBIT records and the checks of SPLIT_CHECK,
CLOSE_TAIL, CLOSE_PACK and CLOSE_LP records through the given maps and returns the number of bytes written, or -1 on
any other record or an unmapped index. The heavy_columns search, prover.stepped and prover.packing_deg53 use it."""

from numba import njit
from ...common.heavy_pack import put


@njit(cache=True, inline="always", _nrt=False)
def read_value(source, pos):
    value = 0
    shift = 0
    while True:
        part = source[pos]
        pos += 1
        value |= (part & 127) << shift
        if part < 128:
            return value, pos
        shift += 7


@njit(cache=True, _nrt=False)
def translate(source, pos, stop, dest, rows, bits):
    cursor = 0
    while pos < stop:
        op = source[pos]
        pos += 1
        dest[cursor] = op
        cursor += 1
        if op == 0x10 or op == 0x12 or op == 0x26:
            value, pos = read_value(source, pos)
            mapped = bits[value] if op == 0x12 else rows[value]
            if mapped < 0:
                return -1
            cursor = put(dest, cursor, mapped)
        elif op == 0x20 or op == 0x21:
            if op == 0x21:
                denom, pos = read_value(source, pos)
                cursor = put(dest, cursor, denom)
            count, pos = read_value(source, pos)
            cursor = put(dest, cursor, count)
            for idx in range(count):
                term, pos = read_value(source, pos)
                target = rows[term]
                if target < 0:
                    return -1
                cursor = put(dest, cursor, target)
                if op == 0x21:
                    weight, pos = read_value(source, pos)
                    cursor = put(dest, cursor, weight)
        else:
            return -1
    return cursor
