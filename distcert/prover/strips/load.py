"""Record writers for the strip search: a varint writer, and certificate(), which writes the chosen terms as CLOSE_PACK,
or as CLOSE_LP with D = 2 when each free qubit may be covered twice."""

from numba import njit


@njit(inline="always")
def emit(out, ptr, number):
    while number >= 128:
        out[ptr] = number | 128
        ptr += 1
        number >>= 7
    out[ptr] = number
    return ptr + 1


@njit(cache=True, _nrt=False)
def certificate(taken, num, half, mult, out, ptr):
    if not half:
        out[ptr] = 0x20
        ptr = emit(out, ptr + 1, num)
        for idx in range(num):
            ptr = emit(out, ptr, taken[idx])
        return ptr
    out[ptr] = 0x21
    out[ptr + 1] = 2
    unique = 0
    for idx in range(num):
        row = taken[idx]
        if mult[row] == 0:
            taken[unique] = row
            unique += 1
        mult[row] += 1
    ptr = emit(out, ptr + 2, unique)
    for idx in range(unique):
        row = taken[idx]
        ptr = emit(out, ptr, row)
        out[ptr] = mult[row]
        ptr += 1
        mult[row] = 0
    return ptr
