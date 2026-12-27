"""Qubit orders that keep the trellis of dp_root narrow.

row_graph_orders sorts the qubits by the ranks of their checks in a reverse Cuthill-McKee order of the checks,
multistart_orders and cm_order give reverse Cuthill-McKee orders of the qubit graph from several start qubits, and
refine_order improves an order greedily, taking within a sliding window the qubit that opens the fewest checks net."""

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee


def row_graph_orders(H):
    """Return three qubit orders from a reverse Cuthill-McKee order of the checks.

    They sort the qubits by the first, last or mean rank of their checks.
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
    """Reorder greedily: among the next `window` qubits of order, take the one that opens the fewest checks net.

    The net count is the number of checks the qubit opens minus those it closes, with a small penalty for later
    qubits.
    """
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


@njit(cache=True)
def cm_order(ap, ai, root):
    """Return the reverse of a breadth-first order of the graph (ap, ai), starting at root, then at unvisited vertices.

    With neighbour lists sorted by degree this is a reverse Cuthill-McKee order.
    """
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
    """Return reverse Cuthill-McKee orders of the qubit graph of H from up to `trials` start qubits."""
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
    # Half of the starts are the lowest-degree qubits, the others are spread evenly over the qubits sorted by degree;
    # both kinds help on grid- and strip-like codes.
    roots = list(roots[: count // 2]) + list(roots[np.linspace(0, len(roots) - 1, count - count // 2).astype(int)])
    return [cm_order(adj.indptr.astype(np.int64), ai.astype(np.int64), int(r)).tolist() for r in roots]
