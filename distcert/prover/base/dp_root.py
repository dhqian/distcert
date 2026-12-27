"""Trellis dynamic programming that closes a whole level at the root with CLOSE_DP.

plan(H, G) searches for a qubit order of small trellis width and returns (order, DP checks, logical representatives,
work), or None. The DP checks are a minimal-span basis of rowspace(H) in that order, and the logical representatives
together with the rows of H span ker G. exact_distance evaluates the recurrence that the checker uses.
"""

import struct
import time

import numpy as np
from numba import njit
from . import trellis_layout as layout
from . import trellis
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

MAX_WIDTH = 28  # at most 256 MiB per one-byte DP table
MAX_WORK = 1 << 34  # the checker's total work limit, across all logical queries
INF = 255


def varint(v):
    out = bytearray()
    while v >= 0x80:
        out.append((v & 0x7F) | 0x80)
        v >>= 7
    out.append(v)
    return bytes(out)


# ---- GF(2) with Python integers as bit masks ----------------------------------------------------------------
def masks(M):
    return [sum(1 << int(q) for q in np.flatnonzero(M[r])) for r in range(M.shape[0])]


def logical_rows(H, G):
    """A basis of ker G modulo rowspace H (k vectors): every nontrivial logical v (H v = 0, v not in rowspace G)
    has <l, v> = 1 for some l."""
    from . import learned

    labels, _ = learned.algebra(H, G)
    active = np.bitwise_or.reduce(labels, axis=0)
    dimension = sum(int(v).bit_count() for v in active)
    out = []
    for j in range(dimension):
        bits = ((labels[:, j // 64] >> np.uint64(j % 64)) & np.uint64(1)).astype(np.uint8)
        out.append(int.from_bytes(np.packbits(bits, bitorder="little").tobytes(), "little"))
    return out


# ---- orders ------------------------------------------------------------------------------------------------
def adjacency(H):
    n = H.shape[1]
    adj = [set() for _ in range(n)]
    for r in range(H.shape[0]):
        qs = np.flatnonzero(H[r]).tolist()
        for a in qs:
            adj[a].update(qs)
    for a in range(n):
        adj[a].discard(a)
    return adj


def bfs(adj, start):
    n = len(adj)
    seen, order, frontier = {start}, [start], [start]
    while frontier:
        nxt = []
        for a in frontier:
            for b in sorted(adj[a], key=lambda x: len(adj[x])):
                if b not in seen:
                    seen.add(b)
                    nxt.append(b)
        order += nxt
        frontier = nxt
    return order + [q for q in range(n) if q not in seen]


def plan(H, G, budget_s=2.0, log=None, logicals=None):
    """(order, DP rows, logical rows, work), or None when no layout fits."""
    t0 = time.perf_counter()
    n = H.shape[1]
    best = None
    candidates = []
    narrowest = n
    seen = set()

    def finish():
        if log:
            log("dp_plan", "rows width", narrowest, "seconds", round(time.perf_counter() - t0, 3))
        if best is None:
            return None
        work, order, rows, L, width = best
        if log:
            log("dp_plan", "logicals", len(L), "width", width, "log2 work", round(float(np.log2(max(work, 1))), 1))
        return order, layout.supports(rows, order), layout.supports(L, order), work

    def consider(order):
        nonlocal best, narrowest
        order = np.asarray(order, dtype=np.int64)
        key = tuple(order)
        if key in seen:
            return
        seen.add(key)
        rows = layout.minimal_span(layout.row_masks(H[:, order]))
        row_width, row_work = layout.quality(rows, n)
        narrowest = min(narrowest, row_width)
        candidates.append((row_width, row_work, order))
        if row_width > MAX_WIDTH:
            return
        if logicals is None:
            L = logical_rows(H[:, order], G[:, order])
        else:
            rank = np.empty(n, dtype=np.int64)
            rank[order] = np.arange(n)
            L = [sum(1 << int(rank[q]) for q in l) for l in logicals]
        L = layout.logical_span_basis(rows, L, n)
        if not L:
            return
        base = layout.profile(rows, n)
        work, width = 0.0, 0
        for v in L:
            load = base + layout.profile([v], n)
            width = max(width, int(load.max(initial=0)))
            if width > MAX_WIDTH:
                return
            work += float(np.exp2(load).sum())
        if work <= MAX_WORK and (best is None or work < best[0]):
            best = work, order, rows, L, width
            if log:
                log(
                    "dp_layout",
                    len(candidates),
                    "width",
                    width,
                    "work",
                    int(work),
                    "seconds",
                    round(time.perf_counter() - t0, 3),
                )

    consider(layout.hierarchical_order(H, G))
    a = csr_matrix(H)
    consider(reverse_cuthill_mckee(a.T @ a, symmetric_mode=True))
    if narrowest <= MAX_WIDTH + 12 and (best is None or best[0] > 30000000):
        for matrix in (H, G):
            if time.perf_counter() - t0 > budget_s:
                return finish()
            for order in trellis.row_graph_orders(matrix):
                consider(order)
                if time.perf_counter() - t0 > budget_s:
                    break
        if best is not None and best[0] <= 3000000000:
            return finish()
        if time.perf_counter() - t0 > budget_s:
            return finish()
        for order in trellis.multistart_orders(H, 16):
            consider(order)
            if time.perf_counter() - t0 > budget_s:
                break
        for _, _, order in sorted(candidates, key=lambda x: x[:2])[:2]:
            for window in (16, 32):
                if time.perf_counter() - t0 > budget_s:
                    break
                consider(trellis.refine_order(H, order, window))
        adj = adjacency(H)
        starts = [min(range(n), key=lambda q: len(adj[q]))]
        starts += np.random.default_rng(1).choice(n, size=min(6, n), replace=False).tolist()
        for root in starts:
            if time.perf_counter() - t0 > budget_s:
                break
            order = bfs(adj, root)
            consider(bfs(adj, order[-1]))
        if time.perf_counter() - t0 < budget_s:
            for order in layout.spectral_orders(adj):
                consider(order)
                if time.perf_counter() - t0 > budget_s:
                    break
    return finish()


# ---- the DP ------------------------------------------------------------------------------------------------
@njit(cache=True)
def _query(order, rptr, ridx, taus, cptr, cidx):
    """min |v| with <r, v> = taus[r] for every row r (rows over all qubits, in this order); INF if none."""
    n = order.shape[0]
    nr = rptr.shape[0] - 1
    pos = np.empty(n, dtype=np.int64)
    for i in range(n):
        pos[order[i]] = i
    ra = np.full(nr, n, dtype=np.int64)
    re = np.full(nr, -1, dtype=np.int64)
    for r in range(nr):
        for u in range(rptr[r], rptr[r + 1]):
            j = pos[ridx[u]]
            if j < ra[r]:
                ra[r] = j
            if j > re[r]:
                re[r] = j
        if re[r] < 0 and taus[r] == 1:
            return INF
    cnt_s = np.zeros(n + 1, dtype=np.int64)
    cnt_e = np.zeros(n + 1, dtype=np.int64)
    width = 0
    diff = np.zeros(n + 1, dtype=np.int64)
    for r in range(nr):
        if re[r] >= 0:
            cnt_s[ra[r] + 1] += 1
            cnt_e[re[r] + 1] += 1
            diff[ra[r]] += 1
            diff[re[r] + 1] -= 1
    cur = 0
    for j in range(n):
        cur += diff[j]
        if cur > width:
            width = cur
    for j in range(n):
        cnt_s[j + 1] += cnt_s[j]
        cnt_e[j + 1] += cnt_e[j]
    sl = np.zeros(cnt_s[n] + 1, dtype=np.int64)
    el = np.zeros(cnt_e[n] + 1, dtype=np.int64)
    fs = cnt_s.copy()
    fe = cnt_e.copy()
    for r in range(nr):
        if re[r] >= 0:
            sl[fs[ra[r]]] = r
            fs[ra[r]] += 1
            el[fe[re[r]]] = r
            fe[re[r]] += 1
    slot_of = np.full(nr, -1, dtype=np.int64)
    slot_row = np.zeros(width + 1, dtype=np.int64)
    T = np.empty(1 << width, dtype=np.uint8)
    scratch = np.empty(1 << width, dtype=np.uint8)
    T[0] = 0
    size = 1
    k = 0
    for j in range(n):
        old_size = size
        for u in range(cnt_s[j], cnt_s[j + 1]):
            r = sl[u]
            slot_of[r] = k
            slot_row[k] = r
            size *= 2
            k += 1
        q = order[j]
        mask = 0
        for u in range(cptr[q], cptr[q + 1]):
            mask |= 1 << slot_of[cidx[u]]
        fused = old_size == size and cnt_e[j + 1] - cnt_e[j] == 1
        fused_both = cnt_s[j + 1] - cnt_s[j] == 1 and cnt_e[j + 1] - cnt_e[j] == 1
        if fused_both:
            # One row starts and one ends here. The starting row contains q, so its parity bit equals the bit
            # chosen for q and selects the predecessor; the ending row must have parity tau.
            r = el[cnt_e[j]]
            s = slot_of[r]
            tau = taus[r]
            oldmask = mask & (old_size - 1)
            if s == k - 1:
                for x in range(old_size):
                    src = x ^ (oldmask if tau else 0)
                    scratch[x] = min(INF, np.int64(T[src]) + tau)
            else:
                low = (1 << s) - 1
                half = old_size >> 1
                for x in range(half):
                    src = ((x >> s) << (s + 1)) | (tau << s) | (x & low)
                    scratch[x] = T[src]
                    scratch[x + half] = min(INF, np.int64(T[src ^ oldmask]) + 1)
            T, scratch = scratch, T
        elif fused:
            # No row starts and one ends here: choosing the bit of q and keeping only parity tau of the ending row
            # are done in one pass.
            r = el[cnt_e[j]]
            s = slot_of[r]
            low = (1 << s) - 1
            tau = taus[r]
            for x in range(size >> 1):
                src = ((x >> s) << (s + 1)) | (tau << s) | (x & low)
                scratch[x] = min(np.int64(T[src]), np.int64(T[src ^ mask]) + 1)
            T, scratch = scratch, T
        elif old_size != size:
            # Every row that starts here contains q, so the new parity bits are all 0 (q not chosen) or all 1 (q
            # chosen); the other states are impossible.
            newmask = mask & ~(old_size - 1)
            for block in range(old_size, size, old_size):
                if block != newmask:
                    for x in range(block, block + old_size):
                        T[x] = INF
            for x in range(old_size):
                T[x ^ mask] = min(INF, np.int64(T[x]) + 1)
        elif mask:
            halfmask = 1
            while (halfmask << 1) <= mask:
                halfmask <<= 1
            lowmask = mask ^ halfmask
            for block in range(0, size, 2 * halfmask):
                for offset in range(halfmask):
                    x = block + offset
                    y = block + halfmask + (offset ^ lowmask)
                    a0 = np.int64(T[x])
                    b0 = np.int64(T[y])
                    na = b0 + 1
                    nb = a0 + 1
                    if na < a0:
                        T[x] = na
                    if nb < b0:
                        T[y] = nb
        for u in range(cnt_e[j], cnt_e[j + 1]):
            r = el[u]
            s = slot_of[r]
            half = size >> 1
            low = (1 << s) - 1
            tau = taus[r]
            if not fused and not fused_both:
                for x in range(half):
                    T[x] = T[((x >> s) << (s + 1)) | (tau << s) | (x & low)]
            size = half
            for kk in range(s, k - 1):
                slot_row[kk] = slot_row[kk + 1]
                slot_of[slot_row[kk]] = kk
            k -= 1
    return int(T[0])


def _csr(lists, n_cols):
    rptr = np.zeros(len(lists) + 1, dtype=np.int64)
    for i, lst in enumerate(lists):
        rptr[i + 1] = rptr[i] + len(lst)
    ridx = np.concatenate([np.asarray(l, dtype=np.int64) for l in lists] + [np.zeros(0, dtype=np.int64)])
    cols = [[] for _ in range(n_cols)]
    for r, lst in enumerate(lists):
        for q in lst:
            cols[int(q)].append(r)
    cptr = np.zeros(n_cols + 1, dtype=np.int64)
    for q in range(n_cols):
        cptr[q + 1] = cptr[q] + len(cols[q])
    cidx = np.array([r for c in cols for r in c] + [0], dtype=np.int64)
    return rptr, ridx, cptr, cidx


def exact_distance(H, order, Lq, Dq=None, progress=None):
    """The smallest DP value over the logical rows, which is the distance of this sector (INF if it exceeds 254)."""
    n = H.shape[1]
    rows = [np.flatnonzero(H[r]) for r in range(H.shape[0])] if Dq is None else Dq
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    masks = [sum(1 << int(rank[q]) for q in qs) for qs in rows]
    best = INF
    slowest = 0.0
    for query, lq in enumerate(Lq):
        tick = time.perf_counter()
        logical = sum(1 << int(rank[q]) for q in lq)
        affine = layout.affine_minimal_span(masks + [logical], [0] * len(rows) + [1])
        if affine is None:
            value = INF
        else:
            qr = layout.supports([v for v, _ in affine], order)
            rptr, ridx, cptr, cidx = _csr(qr, n)
            taus = np.asarray([tau for _, tau in affine], dtype=np.int64)
            value = _query(order, rptr, ridx, taus, cptr, cidx)
        best = min(best, value)
        slowest = max(slowest, time.perf_counter() - tick)
        if progress is not None:
            progress(query + 1, len(Lq), slowest)
    return best


def header(n, m, order, Lq, Dq=None, gens=()):
    """Layout-3 header with the identity priority order, no extra checks, the symmetries gens and a DP section."""
    h = bytearray()
    for v in (n, m, 0, 0, len(gens)):
        h += varint(v)
    for img in gens:
        for q in img:
            h += varint(int(q))
    h += varint(1)
    for q in order:
        h += varint(int(q))
    h += varint(len(Dq) if Dq is not None else 0)
    for qs in Dq or []:
        h += varint(len(qs))
        for q in qs:
            h += varint(int(q))
    h += varint(len(Lq))
    for lq in Lq:
        h += varint(len(lq))
        for q in lq:
            h += varint(int(q))
    return b"FDLB\x03" + struct.pack("<I", len(h)) + bytes(h)


def level(W):
    return bytes([0x01]) + varint(W) + bytes([0x27, 0x01, 0x02])


def certificate(n, m, order, Lq, W, Dq=None, gens=()):
    """Header and a single level closed by CLOSE_DP 1 at the root."""
    return header(n, m, order, Lq, Dq, gens) + level(W)


def warm():
    """Compile the DP kernel on a tiny problem."""
    layout.warm()
    H = np.array([[1, 1, 0], [0, 1, 1]], dtype=np.uint8)
    rptr, ridx, cptr, cidx = _csr([np.flatnonzero(H[0]), np.flatnonzero(H[1]), np.array([0])], 3)
    _query(np.arange(3, dtype=np.int64), rptr, ridx, np.array([0, 0, 1], dtype=np.int64), cptr, cidx)
