"""Varint encoding of numbers, lists of numbers and sparse vectors, as used in layout-5 certificate headers."""


def number(value):
    value = int(value)
    if value < 128:
        return bytes([value])
    return bytes([128 | (value & 127)]) + number(value >> 7)


def numbers(values):
    return b"".join(map(number, values))


def vector(items):
    return number(len(items)) + numbers(items)
