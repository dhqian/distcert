"""Header and class-term encoding for the color-code certificates of triangle.py, and a rotation search.

header wraps the header fields as a layout-5 certificate header, and encode_paths writes vectors as class terms of
class 1 followed by empty projection sections. rotations looks among the first automorphism generators of the Tanner
graph for one of order 3 and returns its three powers, on the qubits and on the checks.
"""

import numpy as np
import igraph as ig
from numba import njit
from .encoding import put as emit
from .quotient import pair_edges, sparse
from . import quotient


def header(data):
    return b"FDLB\x05" + len(data).to_bytes(4, "little") + data


@njit(cache=True, no_cfunc_wrapper=True)
def array_form(ptr, indices):
    data = np.full((len(ptr) - 1, np.max(np.diff(ptr))), -1, np.int32)
    for row in range(len(ptr) - 1):
        for pos in range(ptr[row], ptr[row + 1]):
            data[row, pos - ptr[row]] = indices[pos]
    return data


@njit(cache=True, no_cfunc_wrapper=True)
def encode_paths(masks, buffer, pos):
    for mask in masks:
        pos = emit(buffer, pos, 1)
        pos = emit(buffer, pos, mask.sum())
        for bit in range(len(mask)):
            if mask[bit]:
                pos = emit(buffer, pos, bit)
    pos = emit(buffer, pos, 0)
    return emit(buffer, pos, 0)


def rotations(checks):
    bits = len(checks[2]) - 1
    rows = len(checks[0]) - 1
    points = np.repeat(np.arange(bits), np.diff(checks[2]))
    edges = list(zip(points.tolist(), (checks[3] + bits).tolist()))
    graph = ig.Graph(n=bits + rows, edges=edges)
    generators = graph.automorphism_group(color=[0] * bits + [1] * rows)
    for generator in generators[:8]:
        image = np.asarray(generator[:bits])
        twice = image[image]
        if np.all(image[twice] == np.arange(bits)) and np.any(image != twice):
            action = np.asarray(generator[bits:]) - bits
            if np.all(action[action[action]] == np.arange(rows)):
                return np.array([np.arange(bits), image, twice]), np.array([np.arange(rows), action, action[action]])
    return None


def warmup(ctx):
    array_form(np.arange(4), np.arange(3))
    checks, _ = ctx.toy_codes()["steane"]
    rows, cols = sparse(checks)
    pointers, edges = pair_edges(rows, cols)
    quotient.warmup(rows, cols, pointers, edges)
    encode_paths(np.ones((1, len(cols)), np.uint8), np.empty(4096, np.uint8), 0)
