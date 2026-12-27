"""Proof search for sector X of (3,6)-regular codes with a large automorphism group.

The search applies when every qubit lies in three checks and three stabilizers, every check and stabilizer has weight
six, no two qubits of a check share a second check, the Tanner-graph automorphisms leave at most eight qubit orbits,
and an isomorphism of the Tanner graph exchanges checks and stabilizers. take_over proves the higher levels with the
depth-first search of engine.Tree once the lower ones are proved, by the general search (up to d >= 18 or d >= 20)
or by regular36_dual.
"""

import numpy as np
from .geometry import geometry, arrange
from .engine import Tree
from .periphery import prioritize
from .archive import extend


def regular(adj):
    rows, cols = adj
    if not np.all(cols[:, 0] == 3) or not np.all(rows[:, 0] == 6):
        return False
    pairs = np.sort(cols[rows[:, 1:7], 1:4].reshape(-1, 18), axis=1)
    return np.all((pairs[:, 1:] != pairs[:, :-1]).sum(axis=1) == 12)


def make_board(adj):
    return tuple(np.ascontiguousarray(table[:, 1:]) for side in adj for table in side)


def configured(checks, stabs, geo, order, board=None):
    tree = Tree(checks, stabs, geo, order, board)
    tree.options[3] = 70
    tree.options[6] = 1
    tree.options[16] = 1
    tree.anchor()
    if len(geo[2]) > 2:
        tree.options[[4, 5, 9, 11, 12]] = [5, 19, 16, 20, 1]
    else:
        tree.options[[4, 5, 9, 11, 12]] = [19, -5, 8, 12, -1]
    return tree


def warmup():
    from ..witness_algebra import sparse

    unit = np.eye(41, dtype=np.uint8)
    left = sum(np.roll(unit, shift, axis=1) for shift in [0, 1, 3])
    right = sum(np.roll(unit, shift, axis=1) for shift in [0, 4, 9])
    checks = np.hstack((left, right))
    stabs = np.hstack((right.T, left.T))
    board = make_board((sparse(checks), sparse(stabs)))
    geo = geometry(checks, stabs, board=board)
    tree = configured(checks, stabs, geo, arrange(stabs, geo[2], geo[3], board), board)
    tree.search(8, lambda data: None, 64)
    prioritize(*tree.board[2:], tree.extra, len(geo[2]), 1.1, 6)
    tree.train()
    tree.search(10, lambda data: None)
    tree.train(6, 0.05)
    extend(tree)
    tree.search(10, lambda data: None)


def take_over(run, early=False):
    checks, stabs = run.source
    ctx = run.ctx
    if not regular(run.adj[0]) or not regular(run.adj[1]) or ctx.best_weight is None:
        return False
    board = make_board(run.adj)
    geo = geometry(checks, stabs, board=board)
    if geo[1] is None or len(geo[2]) > 8:
        return False
    best = None
    for idx in range(len(geo[2])):
        parts = geo[2].copy()
        parts[0], parts[idx] = parts[idx], parts[0]
        variant = (*geo[:2], parts, *geo[3:])
        pilot = configured(checks, stabs, variant, arrange(stabs, parts, geo[3], board), board)
        if pilot.search(12, lambda data: None) is not None:
            return False
        if best is None or pilot.progress[0] < best.progress[0]:
            best = pilot
            winner = variant
    best.options[14] = 1
    if best.search(14, lambda data: None) is not None:
        return False
    order = best.order[prioritize(*best.board[2:], best.extra, len(geo[2]), 1.1, 6)]
    tree = configured(checks, stabs, winner, order, board)
    if tree.search(16, lambda data: None, 8192) is not None:
        return False
    tree.train(6, 0.001)
    tree.tilt()
    if run.upper**2 > 1.65 * run.size:
        run.fold(ctx.elapsed() + 0.005, True)
        run.spread(ctx.elapsed() + 0.025, 40)

    def send(data):
        ctx.proof("X", data)

    extend(tree)
    send(tree.head)
    bound = run.proofs[0].bound
    target = bound
    if early and tree.shells and tree.progress[-1] < 90000:
        target = min(ctx.best_weight - 2, 22)
    elif bound < 20 and ctx.best_weight > 20:
        target = 20
    while bound < ctx.best_weight and ctx.time_left() > 0:
        witness = tree.search(target, send, 8192 if target == 20 and not tree.shells else 0)
        if witness is None:
            bound = target + 2
            run.proofs[0].bound = bound
            if target == 20 and bound < ctx.best_weight and not tree.shells:
                tree.train(10, 0.015)
                if tree.progress[-1] >= 500000:
                    extend(tree)
                send(tree.head)
            elif target == 22 and bound < ctx.best_weight and not tree.shells and extend(tree):
                send(tree.head)
        else:
            ctx.submit_if_better("X", witness.tolist())
        if target >= 48:
            break
        target = min(bound, ctx.best_weight - 2)
    return True
