"""Lower-bound search for codes in which every qubit has column weight 4 and two rows share at most one qubit; the sums
of two rows through a qubit are declared as extra checks. The runner calls run() on such codes with even weights and
few qubit orbits; it proves levels W = target, target + 2, ... with deg4_pairs.tree until a level fails or the time runs
out."""

import numpy as np

from ..header_encoding import number
from ..front.sparse.conversion import sparse_matrix
from ..front.sparse.kernels import is_stab
from .layout import prepare
from .tree import allocate, search


def level(graph, order, split, limit, output, send, basis):
    live, aux, stack = allocate(graph)
    prefix = b"\x01" + number(limit) + split
    while True:
        end, status = search(graph, order, live, aux, stack, output, limit)
        failed = False
        if status == 2:
            state = np.empty(len(order), np.int8)
            state[order] = live[0]
            failed = not is_stab(state, basis, np.empty(basis.shape[1], np.uint64))
        chunk = prefix + output[:end].tobytes()
        prefix = b""
        if status == 1 or failed:
            chunk += b"\x03" if failed else b"\x02"
        if chunk:
            send(chunk)
        if status == 1 or failed:
            return -1 if failed else int(stack[2][3])


def run(ctx, check, stab, groups, syms, basis, target):
    plan = prepare(check, stab, groups, syms)
    if plan is None:
        return False
    graph, order, head, split = plan
    output = np.empty(1 << 19, np.uint8)
    ctx.proof(head)
    for limit in range(target, ctx.upper_bound, 2):
        nodes = level(graph, order, split, limit, output, ctx.proof, basis)
        ctx.log("deg4_pairs", limit, nodes, ctx.elapsed())
        if nodes < 0 or ctx.time_left() < 0.001:
            break
    return True


def warmup(ctx):
    order = np.arange(8)
    check = sparse_matrix(np.eye(8, dtype=np.uint8).repeat(4, axis=0), order)
    stab = sparse_matrix(np.zeros((1, 8), np.uint8), order)
    graph, order, head, split = prepare(check, stab, [[bit] for bit in order], [])
    level(graph, order, split, 2, np.empty(1 << 19, np.uint8), ctx.proof, np.zeros((8, 1), np.uint64))
