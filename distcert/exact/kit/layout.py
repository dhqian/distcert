"""Qubit orders and minimal-span row bases for the trellis dynamic program (CLOSE_DP) of dp_root and nested.

A mask is a Python integer whose bit i stands for the qubit at position i of the chosen order. Every row returned
is a linear combination of the input rows, so it lies in their row space as the DP section of the header requires.
"""

import math
import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee


def row_masks(matrix):
    packed = np.packbits(matrix, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


def minimal_span(rows):
    """A basis of the span of `rows` in which no two rows share a first position or a last position.

    Elimination on first positions makes the starts distinct. Elimination on last positions, taking the rows in
    decreasing order of their starts, then makes the ends distinct and keeps every start.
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
    """minimal_span for the equations <row, x> = target.

    Returns (row, target) pairs with distinct first and distinct last positions that have the same solutions as the
    input equations, or None when the equations are inconsistent.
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
    """Logical rows for the DP section: len(logicals) vectors that span the logicals modulo the span of `rows`.

    The candidates are the rows of the minimal-span elimination of `rows` and `logicals` that involve a logical. They
    are taken greedily in increasing order of the estimated DP work of their query (the rows plus this one), skipping
    a candidate whose logical part depends on those already chosen. If this fails, each logical is only shortened.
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
    diff = np.zeros(n + 1, dtype=np.int64)
    for v in rows:
        if v:
            diff[(v & -v).bit_length() - 1] += 1
            diff[v.bit_length()] -= 1
    return np.cumsum(diff)[:n]


def quality(rows, n):
    w = profile(rows, n)
    peak = int(w.max(initial=0))
    try:
        work = math.ldexp(float(np.exp2(w - peak).sum()), peak)
    except OverflowError:
        work = float("inf")
    return peak, work


def spectral_orders(adj):
    """Qubit orders by projections of the two lowest nonzero Laplacian eigenvectors of the graph onto 12 directions."""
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
    adj = [{q - 1, q + 1} & set(range(6)) for q in range(6)]
    list(spectral_orders(adj))


def hierarchical_order(H, G):
    """Qubit order in which, for every w, each connected component of the rows of H and G of weight ≤ w is contiguous.

    The rows are merged one weight class at a time, so the order does not depend on the order of the rows within a
    class. Light local checks form blocks before heavier checks join them.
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
    """Shrink the span of the logical representative v by adding rows that lie inside it and share an endpoint."""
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


def row_graph_orders(H):
    """Three qubit orders from a reverse Cuthill-McKee order of the rows of H.

    The qubits are sorted by the first, the last and the mean rank of the rows that contain them.
    """
    if H.shape[0] == 0:
        return [list(range(H.shape[1]))]
    a = csr_matrix(H)
    rows = reverse_cuthill_mckee(a @ a.T, symmetric_mode=True)
    rank = np.empty(len(rows), dtype=np.int64)
    rank[rows] = np.arange(len(rows))
    supports = [np.flatnonzero(H[:, q]).tolist() for q in range(H.shape[1])]
    coords = []
    for s in supports:
        r = sorted(int(rank[j]) for j in s)
        coords.append((r[0], r[-1], sum(r) / len(r)) if r else (-1, -1, -1))
    return [sorted(range(H.shape[1]), key=lambda q: (coords[q][k], coords[q][2], q)) for k in range(3)]


def refine_order(H, order, window=16):
    """Greedy reordering of `order`: among its next `window` qubits, take the one that minimizes the number of rows
    it opens minus the number of rows it closes, preferring earlier qubits."""
    n = H.shape[1]
    supports = [np.flatnonzero(H[:, q]).tolist() for q in range(n)]
    remain = H.sum(axis=1).astype(np.int64)
    seen = np.zeros(H.shape[0], dtype=np.uint8)
    result = []
    pending = []
    nextq = 0
    while nextq < n or pending:
        while nextq < n and len(pending) < window:
            pending.append(order[nextq])
            nextq += 1
        besti = 0
        bestcost = float("inf")
        for i, q in enumerate(pending):
            start = sum(not seen[r] for r in supports[q])
            finish = sum(remain[r] == 1 for r in supports[q])
            cost = start - finish + 0.02 * i
            if cost < bestcost:
                besti, bestcost = i, cost
        q = pending.pop(besti)
        result.append(q)
        for r in supports[q]:
            seen[r] = 1
            remain[r] -= 1
    return result


@njit(cache=True, no_cfunc_wrapper=True)
def cm_order(ap, ai, root):
    """Reversed breadth-first order of the graph in CSR form (ap, ai), from `root` and then from any unvisited
    vertex."""
    n = len(ap) - 1
    seen = np.zeros(n, dtype=np.uint8)
    queue = np.empty(n, dtype=np.int64)
    tail = 0
    for trial in range(n + 1):
        r = root if trial == 0 else trial - 1
        if seen[r]:
            continue
        head = tail
        queue[tail] = r
        tail += 1
        seen[r] = 1
        while head < tail:
            q = queue[head]
            head += 1
            for z in range(ap[q], ap[q + 1]):
                v = ai[z]
                if not seen[v]:
                    seen[v] = 1
                    queue[tail] = v
                    tail += 1
    return queue[::-1].copy()


def multistart_orders(H, trials=24):
    """cm_order on the qubit graph of H from `trials` roots; neighbours are visited in increasing order of degree."""
    a = csr_matrix(H)
    adj = (a.T @ a).tocsr()
    adj.setdiag(0)
    adj.eliminate_zeros()
    degree = np.diff(adj.indptr)
    ai = adj.indices.copy()
    for q in range(H.shape[1]):
        s, e = adj.indptr[q : q + 2]
        ai[s:e] = sorted(ai[s:e], key=lambda v: int(degree[v]))
    roots = np.argsort(degree)
    count = min(trials, len(roots))
    # Both low-degree starts and widely separated starts help on grids and strips.
    roots = list(roots[: count // 2]) + list(roots[np.linspace(0, len(roots) - 1, count - count // 2).astype(int)])
    return [cm_order(adj.indptr.astype(np.int64), ai.astype(np.int64), int(r)).tolist() for r in roots]
