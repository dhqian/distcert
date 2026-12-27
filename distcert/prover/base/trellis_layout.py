"""Qubit orders and minimal-span bases for the trellis DP of dp_root.

All masks in this module are integers whose bit i stands for the qubit at position i of the order under
consideration. The rows produced are sums of input checks, so every vector of ker H satisfies them.
"""

import math

import numpy as np


def row_masks(matrix):
    """Return the rows of a 0/1 matrix as integer masks (bit i is column i)."""
    packed = np.packbits(matrix, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


def minimal_span(rows):
    """Return a basis of the span of rows whose elements have distinct first and distinct last positions.

    Elimination on the first positions makes the starts distinct. Processing these rows from the last start
    backwards, elimination on the last positions then makes the ends distinct without changing any start.
    """
    left = {}
    for v in rows:
        while v:
            p = (v & -v).bit_length() - 1
            if p not in left:
                left[p] = v
                break
            v ^= left[p]
    right = {}
    for p in sorted(left, reverse=True):
        v = left[p]
        while v:
            e = v.bit_length() - 1
            if e not in right:
                right[e] = v
                break
            v ^= right[e]
    return list(right.values())


def affine_minimal_span(rows, targets):
    """Return an equivalent system of equations ⟨v, x⟩ = target in minimal-span form, or None if it is inconsistent.

    The result is a list of (v, target) pairs; targets are XORed along with the rows, so they may be bit masks.
    """
    left = {}
    for v, target in zip(rows, targets):
        while v:
            p = (v & -v).bit_length() - 1
            if p not in left:
                left[p] = (v, target)
                break
            r, tau = left[p]
            v ^= r
            target ^= tau
        if not v and target:
            return None
    right = {}
    for p in sorted(left, reverse=True):
        v, target = left[p]
        while v:
            e = v.bit_length() - 1
            if e not in right:
                right[e] = (v, target)
                break
            r, tau = right[e]
            v ^= r
            target ^= tau
        if not v and target:
            return None
    return list(right.values())


def logical_span_basis(rows, logicals, n):
    """Choose logical rows that, together with rows, span the same space as rows and logicals, for cheap DP queries.

    The candidates are the elements of a minimal-span form of rows and logicals that involve some logical. They are
    taken in order of query work (the work of the trellis with the candidate's span added) as long as their logical
    parts stay independent. If no full set is found, the given logicals are returned with their spans shrunk.
    """
    tagged = affine_minimal_span(rows + logicals, [0] * len(rows) + [1 << j for j in range(len(logicals))])
    if tagged is None:
        return [shorten(v, rows) for v in logicals]
    base = profile(rows, n)
    prefix = np.concatenate(([0.0], np.cumsum(np.exp2(base))))
    peak = int(base.max(initial=0))
    candidates = []
    for v, tag in tagged:
        if not tag:
            continue
        a, e = (v & -v).bit_length() - 1, v.bit_length() - 1
        width = max(peak, int(base[a : e + 1].max(initial=0)) + 1)
        work = prefix[-1] + prefix[e + 1] - prefix[a]
        candidates.append((width > 28, work, width, a, e, v, tag))
    chosen, labels = [], {}
    for _, _, _, _, _, v, tag in sorted(candidates):
        residual = tag
        while residual:
            p = residual.bit_length() - 1
            if p not in labels:
                labels[p] = residual
                chosen.append(v)
                break
            residual ^= labels[p]
        if len(chosen) == len(logicals):
            return chosen
    return [shorten(v, rows) for v in logicals]


def profile(rows, n):
    """Return for each position the number of row spans that cover it (the trellis width there)."""
    diff = np.zeros(n + 1, dtype=np.int64)
    for v in rows:
        if v:
            diff[(v & -v).bit_length() - 1] += 1
            diff[v.bit_length()] -= 1
    return np.cumsum(diff)[:n]


def quality(rows, n):
    """Return (peak width, work) of the trellis of rows, the work being the sum of 2^width over the positions."""
    w = profile(rows, n)
    peak = int(w.max(initial=0))
    try:
        work = math.ldexp(float(np.exp2(w - peak).sum()), peak)
    except OverflowError:
        work = float("inf")
    return peak, work


def spectral_orders(adj):
    """Yield orders along 12 directions in the plane of the two lowest nonzero Laplacian eigenvectors of adj.

    adj lists the neighbours of each qubit. Nothing is yielded for fewer than 6 qubits or if the eigensolver fails.
    """
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import laplacian
    from scipy.sparse.linalg import eigsh

    n = len(adj)
    if n < 6:
        return
    src, dst = [], []
    for q, neighbors in enumerate(adj):
        src.extend([q] * len(neighbors))
        dst.extend(neighbors)
    graph = csr_matrix((np.ones(len(src)), (src, dst)), shape=(n, n))
    try:
        # A small negative shift includes the constant mode and repeated modes
        # reliably; unshifted SM can skip one member of a repeated eigenspace.
        values, vectors = eigsh(
            laplacian(graph),
            k=4,
            sigma=-1e-5,
            which="LM",
            tol=1e-6,
            maxiter=200,
            v0=np.random.default_rng(3).normal(size=n),
        )
    except Exception:
        return
    positive = [j for j in np.argsort(values) if values[j] > 1e-7]
    if len(positive) < 2:
        return
    x, y = vectors[:, positive[0]], vectors[:, positive[1]]
    for angle in np.linspace(0, np.pi, 12, endpoint=False):
        yield np.argsort(np.cos(angle) * x + np.sin(angle) * y).astype(np.int64)


def warm():
    """Run `spectral_orders` once on a six-vertex path."""
    adj = [{q - 1, q + 1} & set(range(6)) for q in range(6)]
    list(spectral_orders(adj))


def hierarchical_order(H, G):
    """Return a qubit order in which the components joined by rows of H and G of weight ≤ w are contiguous, for all w.

    All rows of one weight are merged at once, so the grouping does not depend on the order of the rows; light local
    rows form blocks before heavier rows join them.
    """
    n = H.shape[1]
    parent = list(range(n))
    size = [1] * n
    trees = list(range(n))
    buckets = {}
    for M in (H, G):
        for row in M:
            qs = np.flatnonzero(row).tolist()
            if len(qs) > 1:
                buckets.setdefault(len(qs), []).append(qs)

    def find(q):
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    for weight in sorted(buckets):
        roots = {}
        for qs in buckets[weight]:
            rs = {find(q) for q in qs}
            for r in rs:
                roots.setdefault(r, trees[r])
            root = max(rs, key=lambda r: size[r])
            for r in rs:
                if r != root:
                    parent[r] = root
                    size[root] += size[r]
        groups = {}
        for r, tree in roots.items():
            groups.setdefault(find(r), []).append(tree)
        for r, children in groups.items():
            trees[r] = children[0] if len(children) == 1 else children
    forest = [trees[q] for q in range(n) if find(q) == q]
    order = []
    stack = list(reversed(forest))
    while stack:
        node = stack.pop()
        if isinstance(node, int):
            order.append(node)
        else:
            stack.extend(reversed(node))
    return np.array(order, dtype=np.int64)


def supports(rows, order):
    """Return the qubit supports of the masks, positions being indices into `order`."""
    out = []
    for v in rows:
        qs = []
        while v:
            bit = v & -v
            qs.append(int(order[bit.bit_length() - 1]))
            v ^= bit
        out.append(np.array(qs, dtype=np.int64))
    return out


def shorten(v, rows):
    """Shrink the span of a logical representative v by adding rows that lie within its span.

    The rows used start at the first position of v or end at its last position.
    """
    left = {(r & -r).bit_length() - 1: r for r in rows}
    right = {r.bit_length() - 1: r for r in rows}
    while v:
        a, e = (v & -v).bit_length() - 1, v.bit_length() - 1
        r = left.get(a, 0)
        if r and r.bit_length() - 1 <= e:
            v ^= r
            continue
        r = right.get(e, 0)
        if r and (r & -r).bit_length() - 1 >= a:
            v ^= r
            continue
        break
    return v
