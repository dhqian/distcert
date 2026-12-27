"""Lower bounds from projections onto small codes, tried by the runner before its tree searches. probe() splits the
qubits into fibers (connected components of the relation "share a row of G but no row of H"), discover() collects
families of fibers of equal size related by bijections (fiber_transport), and prove() projects the code onto qubit
groups of these families (fiber_algebra), computes the distances of the projected codes and writes a layout-5
certificate with class rows and projection terms whose single level is closed by SPLIT_CLASS and CLOSE_PROJ."""

import time

import numpy as np
from numba import njit

from .fiber_certificate import projected_distances
from .fiber_certificate.encode import header, projected_level
from .front.sparse.kernels import ones_in_span
from .fiber_transport import decomposition, row_words, transpose_words
from .fiber_algebra import (
    projections as sparse_projections,
    Accumulator,
    restricted_rank,
    basis_owned,
    expand_basis,
    reduce_vector,
)
from .front.sparse.sparse_tools import transpose_csr


@njit(cache=True)
def exclusive_components(cp, ci, gp, gi, weights):
    n = cp.size - 1
    parent = np.arange(n, dtype=np.int64)
    work = 0
    for weight in weights:
        work += weight * weight
    if work > 4000000:
        return parent
    rp = np.zeros(weights.size + 1, dtype=np.int64)
    for r in range(weights.size):
        rp[r + 1] = rp[r] + weights[r]
    ri = np.empty(gi.size, dtype=np.int64)
    cursor = rp[:-1].copy()
    for q in range(n):
        for t in range(gp[q], gp[q + 1]):
            r = gi[t]
            ri[cursor[r]] = q
            cursor[r] += 1
    masks = np.zeros(n, np.uint64)
    for q in range(n):
        for t in range(cp[q], cp[q + 1]):
            masks[q] |= np.uint64(1) << np.uint64(ci[t] % 64)
    for r in range(weights.size):
        for t in range(rp[r], rp[r + 1]):
            a = ri[t]
            for s in range(t + 1, rp[r + 1]):
                b = ri[s]
                common = False
                if masks[a] & masks[b]:
                    x, y = cp[a], cp[b]
                    while x < cp[a + 1] and y < cp[b + 1]:
                        if ci[x] == ci[y]:
                            common = True
                            break
                        if ci[x] < ci[y]:
                            x += 1
                        else:
                            y += 1
                if not common:
                    u, v = a, b
                    while parent[u] != u:
                        parent[u] = parent[parent[u]]
                        u = parent[u]
                    while parent[v] != v:
                        parent[v] = parent[parent[v]]
                        v = parent[v]
                    parent[u] = v
    for q in range(n):
        a = q
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        parent[q] = a
    return parent


def probe(H, G, ctx, parity_unknown=False):
    started = time.perf_counter()
    cp, ci, _, _, gp, gi, weights = ctx.sparse_data[:7]
    labels = exclusive_components(cp, ci, gp, gi, weights)
    sizes = np.bincount(labels, minlength=H.shape[1])
    eligible = sizes[(sizes >= 2) & (sizes <= 512)]
    target = int(ctx.upper_bound) - int(parity_unknown or ctx.sparse_even or ctx.sparse_odd)
    # A projection onto a family of fibers proves at most the number of fibers in it, so give up unless some
    # fiber size occurs at least `target` times.
    if eligible.size < 2 or np.bincount(eligible).max(initial=0) < target:
        ctx.startup_state["fiber_probe_s"] = round(time.perf_counter() - started, 6)
        return None
    row_weights = np.diff(ctx.sparse_data[2])
    if int(np.dot(row_weights, row_weights)) > 4000000:
        ctx.startup_state["fiber_probe_s"] = round(time.perf_counter() - started, 6)
        return None
    ctx.startup_state["fiber_probe_s"] = round(time.perf_counter() - started, 6)
    return labels


def discover(H, G, ctx, labels=None):
    if labels is None:
        labels = probe(H, G, ctx)
    if labels is None:
        return None
    started = time.perf_counter()
    cp, ci, rp, ri, gp, gi = ctx.sparse_data[:6]
    fibers, families = decomposition(rp, ri, labels)
    floor = getattr(ctx, "early_bound", 0)
    families = [(a, maps) for a, maps in families if len(maps) > floor]
    ctx.startup_state["fiber_prepare_s"] = round(time.perf_counter() - started, 6)
    if not families:
        return None
    ctx.startup_state["fiber_families"] = [len(maps) for _, maps in families]
    return None, None, None, None, (fibers, families)


def prove(H, G, ctx, prepared):
    started = time.perf_counter()
    n, m = H.shape[1], H.shape[0]
    hr, gr, hc, gc, decomposition = prepared
    hp = getattr(ctx, "sparse_h_basis", None)
    hindex = None
    if hp is None:
        _, _, rp, ri = ctx.sparse_data[:4]
        hp = row_words(rp, ri, n)
        rank_h, hindex = basis_owned(hp, n)
    else:
        rank_h = int(np.count_nonzero(hp[np.arange(n), np.arange(n) // 64]))

    def restore_basis():
        if hindex is not None:
            ctx.sparse_h_basis = expand_basis(hp, hindex)

    gp, gi = ctx.sparse_data[4:6]
    grp, gri = transpose_csr(gp, gi, len(G))
    rank_g, _ = restricted_rank(grp, gri, hp) if hindex is None else restricted_rank(grp, gri, hp, hindex)
    k = n - rank_h - rank_g
    if hindex is None:
        ctx.sparse_even = ones_in_span(hp, n)
    else:
        ones = np.full(hp.shape[1], np.uint64(0xFFFFFFFFFFFFFFFF), np.uint64)
        if n % 64:
            ones[-1] = (np.uint64(1) << np.uint64(n % 64)) - np.uint64(1)
        ctx.sparse_even = reduce_vector(ones, hp, hindex) < 0
    ctx.sparse_odd = k == 1 and not ctx.sparse_even and not np.any(ctx.sparse_data[6] % 2)
    ctx.startup_state["fiber_rank_s"] = round(time.perf_counter() - started, 6)
    accumulator = Accumulator(hp, k, hindex)
    deadline = min(ctx.deadline - 0.05, time.perf_counter() + 1.0)
    gp, gi = ctx.sparse_data[4:6]
    for pd in sparse_projections(decomposition, gp, gi, len(G), hp, hindex):
        if time.perf_counter() >= deadline:
            break
        if pd["rank"] > 14:
            continue
        accumulator.add(pd, projected_distances(pd))
        if accumulator.distance >= int(ctx.upper_bound):
            break
    best = accumulator.distance
    ctx.startup_state.update(
        fiber_s=round(time.perf_counter() - started, 6), fiber_covered=len(accumulator.selected), fiber_dimension=k
    )
    if best <= getattr(ctx, "early_bound", 0):
        restore_basis()
        return False
    W = min(best, int(ctx.upper_bound)) - 1
    even, odd = ctx.sparse_even, ctx.sparse_odd
    bound = W + 1 + int((even and W % 2 == 0) or (odd and W % 2 == 1))
    classes, projections, terms = accumulator.certificate_data()
    if (
        len(terms) > 1 << 16
        or sum(v.bit_count() for v in classes) > 1 << 22
        or sum(len(group) for pd in projections for group in pd["groups"]) > 1 << 22
        or sum(row.bit_count() for pd in projections for row in pd["checks"]) > 1 << 22
    ):
        ctx.startup_state["fiber_refusal"] = "header_entries"
        restore_basis()
        return False
    encode_started = time.perf_counter()
    cert = header(n, m, classes=classes, projections=projections, terms=terms)
    if len(cert) - 9 > 1 << 26:
        ctx.startup_state["fiber_refusal"] = "header_bytes"
        restore_basis()
        return False
    cert += projected_level(W, len(terms))
    ctx.startup_state["fiber_encode_s"] = round(time.perf_counter() - encode_started, 6)
    ctx.proof(cert)
    ctx.early_bound = max(ctx.early_bound, bound)
    ctx.early_weight = max(ctx.early_weight, W)
    ctx.startup_state.update(fiber_bound=bound, fiber_bytes=len(cert))
    ctx.log("fiber_stage", dict(ctx.startup_state))
    if bound < int(ctx.upper_bound):
        restore_basis()
    return bound >= int(ctx.upper_bound)


def warmup(ctx):
    from .front.sparse.conversion import sparse_matrix
    from .fiber_algebra import warm

    warm()
    header(2, 1, classes=[1], projections=[dict(groups=[[0], [1]], checks=[3])], terms=[(0, 1, 2, 1)])
    for H, G in ctx.toy_codes().values():
        order = np.arange(H.shape[1], dtype=np.int64)
        _, _, cp, ci, _, _ = sparse_matrix(H, order)
        _, _, gp, gi, weights, _ = sparse_matrix(G, order)
        exclusive_components(cp, ci, gp, gi, weights)
        _, _, rp, ri, _, _ = sparse_matrix(H, order)
        labels = exclusive_components(cp, ci, gp, gi, weights)
        decomposition(rp, ri, labels)
        row_words(rp, ri, H.shape[1])
        transpose_words(cp, ci, len(H))
        transpose_csr(gp, gi, len(G))
