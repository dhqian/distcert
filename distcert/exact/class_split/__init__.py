"""Proof search for sector X with a split on logical classes, for symmetric codes with few logical qubits.

take_over applies to codes with an X-Z duality, kernel vectors of even weight only, every qubit in three checks and
three stabilizers, rows of weight at most ten, between one and six logical qubits, and at most eight qubit orbits of
at least 64 qubits each. Except early in a run in which d >= 16 is proved and the upper bound is far away, it first
lets the general search reach d >= 22. It then collects light logical operators of sector Z in each logical class
(library.collect), which become the class rows and class terms of the header, and proves the higher levels with
tree.Tree.
"""

import numpy as np
from .linear import Space
from .library import collect, incidence, expand, collapse, Bucket
from .tree import Tree
from .stream import assemble, encode_shell


def warmup(ctx):
    stab, check = ctx.toy_codes()["toric3"]
    rng = np.random.default_rng(0)
    main, side = Space(check, rng), Space(stab, rng)
    order = np.arange(main.size)
    generators = [order]
    tree = Tree(main, side, generators, [order])
    library = collect(main, side, generators, ctx, "Z", 4, 2, 64)
    incidence(order.astype(np.int32)[:, None], order, order[:1], main.size)
    expand(order.astype(np.int32)[:, None], order, order[:1])
    collapse(main.csr, order[None, :])
    encode_shell(assemble(np.tile(np.arange(6), (3, 1)), np.tile(np.arange(3), (6, 1)), 6))
    if not library:
        library = [Bucket()]
        library[0].add(np.array([[0]], np.int32))
    tree.configure(library)
    tree.level(ctx, "X", 2)


def take_over(run, hx, hz):
    if run.dual is None or run.expanded or not run.even[0] or not run.gens:
        return False
    dimension = run.size - 2 * run.fac[1][2]
    proof = run.proofs[0]
    roots, orbit = proof.problem[0][2:4]
    if not (
        0 < dimension <= 6
        and len(roots) <= 8
        and np.bincount(orbit).min() >= 64
        and run.size**2 <= 12000000
        and all(np.all(degree == 3) for degree in run.degrees)
        and max(rows.shape[1] for rows, cols in run.adj) <= 11
        and len(hz) < 65536
    ):
        return False
    ctx = run.ctx
    early = proof.bound >= 16 and proof.bound + 8 < run.upper and ctx.elapsed() < 0.25
    if not early:
        if run.lower(0.95, 22):
            return True
        while proof.state is not None or proof.bound < 22:
            if ctx.time_left() <= 0 or proof.bound >= run.upper:
                return True
            proof.advance(90000)
    if proof.bound + 4 >= run.upper or ctx.time_left() < 4.0:
        return False
    groups = [np.flatnonzero(orbit == index) for index in range(len(roots))]
    generators = [image.astype(np.int64) for image in proof.syms]
    main, side = Space(hz, run.rng), Space(hx, run.rng)
    library = collect(main, side, generators, ctx, "Z", 78, 4, 7900)
    if not library or min(map(len, library)) < 2000:
        return False
    tree = Tree(main, side, generators, groups)
    tree.configure(library)
    if proof.state is not None:
        ctx.proof(proof.name, b"\x03")
    tree.lower = max(proof.bound, min(run.upper - 2, 22))
    ctx.log("class-proof", tree.lower, [len(group) for group in library], ctx.elapsed())
    while ctx.time_left() > 0 and tree.lower < min(ctx.best_weight or run.upper, tree.upper):
        if tree.level(ctx, "X", tree.lower) == 0:
            break
        proof.bound = max(proof.bound, tree.lower)
    return True
