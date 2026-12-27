"""Streaming checker for lower-bound certificates (certificate language v5, which accepts v1 to v4; a stream may
hold several certificates in a row), numba.

The checker is an incremental state machine: the node state (qubit labels, syndrome, number of unsatisfied
original checks, weight, B·In for the stabilizer test) is updated qubit by qubit, and an explicit frame stack
replaces recursion.  The certificate is fed in arbitrary chunks; a record is parsed in full before any state
changes, so an incomplete record at the end of a chunk waits for more data.

Header parsing and symmetry verification run once in Python; the tree runs in `_step`.
"""

from __future__ import annotations

import struct

import numpy as np
from numba import njit

from .. import gf2
from .common import (
    DP_ROWS_FACTOR,
    EXTRA_COUNT_FACTOR,
    EXTRA_TOTAL_FACTOR,
    MAGIC,
    MAX_DP_BUDGET,
    MAX_DP_ENTRIES,
    MAX_DP_WIDTH,
    MAX_DP_WORK,
    MAX_ENUM_DIM,
    MAX_HEADER_BYTES,
    MAX_LP_VALUE,
    MAX_REGION_ENTRIES,
    MAX_REGIONS,
    MAX_STAB_ROWS,
    MAX_SYMS,
    MAX_TAIL,
    MAX_CLASS_ENTRIES,
    MAX_PROJ_ENTRIES,
    MAX_PROJ_TERMS,
    MAX_PROJ_DIM,
    MAX_CYCLE_LEN,
    MAX_CYCLE_CHILDREN,
    MAX_CYCLE_WORK,
    OP_SPLIT_CLASS,
    OP_SPLIT_CYCLE,
    OP_CLOSE_PROJ,
    OP_CLOSE_CYCLE,
    MAX_VARINT_BYTES,
    OP_ABORT,
    OP_CLOSE_DP,
    OP_CLOSE_ENUM,
    OP_CLOSE_LIN,
    OP_CLOSE_LP,
    OP_CLOSE_PACK,
    OP_CLOSE_STAB,
    OP_CLOSE_SUBSET,
    OP_CLOSE_TAIL,
    OP_END,
    OP_LEVEL,
    OP_SPLIT_CHECK,
    OP_SPLIT_CHECK_ORD,
    OP_SPLIT_QUBIT,
    OP_SPLIT_SYM,
    VARINT_LIMIT,
    VERSIONS,
    CheckReport,
    LevelResult,
)

# modes
M_LEVEL, M_REC, M_END, M_ABORT = 0, 1, 2, 3
# scalar slots
(
    S_MODE,
    S_W,
    S_w,
    S_NFREE,
    S_UNSAT,
    S_DEPTH,
    S_POOL,
    S_NODES,
    S_STAMP,
    S_EV,
    S_EVW,
    S_REASON,
    S_WITLEN,
    S_POOLNEED,
    S_NREG,
    S_NCT,
    S_CLS,
    S_GIRTH,
    S_NONCANON,
    S_CYCREADY,
    S_CYCREC,
    S_CYCL,
    S_CYCT,
) = range(23)
N_SCALARS = 23
# S_NREG: the regions declared by a layout-4 header (rows of rptr after the checks); S_NCT: the class terms of a
# layout-5 header (rows after the regions).  Layout-5 contexts of the current node, kept per subtree by the
# frames: S_CLS the class context (0: none), S_GIRTH the cycle-length context (0: none), S_NONCANON 1 when the
# subtree covers images pi(v) rather than v (no equality case of CLOSE_STAB).  S_CYCREADY / S_CYCREC / S_CYCL /
# S_CYCT: the hand-off of a SPLIT_CYCLE record to the Python driver, which enumerates its children.
# return codes
R_NEED_DATA, R_EVENT, R_REJECT, R_NEED_POOL, R_NEED_CYCLE = 0, 1, 2, 3, 4
# events
EV_START, EV_PROVED, EV_FAILED, EV_FAILED_END, EV_ABORTED = 1, 2, 3, 4, 5
# frames
FR_CHECK, FR_QUBIT, FR_SYM, FR_CLASS, FR_CYCLE = 0, 1, 2, 3, 4
# node entry
E_OPEN, E_CLOSED, E_FAILED = 0, 1, 2

REASONS = [
    "",
    "expected_level",
    "level_range",
    "varint_long",
    "varint_range",
    "unexpected_op",
    "check_range",
    "split_check_satisfied",
    "split_order",
    "split_qubit",
    "sym_count",
    "sym_range",
    "sym_moves_fixed",
    "close_checks",
    "close_check_satisfied",
    "close_overlap",
    "close_bound",
    "lp_value",
    "close_lin",
    "enum_dim",
    "expected_end",
    "expected_abort",
    "stab_rows",
    "stab_bound",
    "subset_qubits",
    "subset_syndrome",
    "tail_check",
    "tail_budget",
    "tail_completion",
    "dp_absent",
    "dp_mode",
    "dp_budget",
    "dp_width",
    "dp_work",
    "dp_bound",
    "region_hit",
    "class_absent",
    "class_context",
    "class_term",
    "proj_range",
    "proj_context",
    "proj_bound",
    "cycle_in",
    "cycle_len",
    "cycle_degree",
    "cycle_moore",
    "cycle_sym",
    "cycle_count",
    "cycle_work",
    "cycle_context",
    "cycle_walk",
    "sym_context",
]
(
    X_NONE,
    X_EXPECTED_LEVEL,
    X_LEVEL_RANGE,
    X_VARINT_LONG,
    X_VARINT_RANGE,
    X_UNEXPECTED_OP,
    X_CHECK_RANGE,
    X_SPLIT_CHECK_SAT,
    X_SPLIT_ORDER,
    X_SPLIT_QUBIT,
    X_SYM_COUNT,
    X_SYM_RANGE,
    X_SYM_MOVES,
    X_CLOSE_CHECKS,
    X_CLOSE_SAT,
    X_CLOSE_OVERLAP,
    X_CLOSE_BOUND,
    X_LP_VALUE,
    X_CLOSE_LIN,
    X_ENUM_DIM,
    X_EXPECTED_END,
    X_EXPECTED_ABORT,
    X_STAB_ROWS,
    X_STAB_BOUND,
    X_SUBSET_QUBITS,
    X_SUBSET_SYNDROME,
    X_TAIL_CHECK,
    X_TAIL_BUDGET,
    X_TAIL_COMPLETION,
    X_DP_ABSENT,
    X_DP_MODE,
    X_DP_BUDGET,
    X_DP_WIDTH,
    X_DP_WORK,
    X_DP_BOUND,
    X_REGION_HIT,
    X_CLASS_ABSENT,
    X_CLASS_CONTEXT,
    X_CLASS_TERM,
    X_PROJ_RANGE,
    X_PROJ_CONTEXT,
    X_PROJ_BOUND,
    X_CYCLE_IN,
    X_CYCLE_LEN,
    X_CYCLE_DEGREE,
    X_CYCLE_MOORE,
    X_CYCLE_SYM,
    X_CYCLE_COUNT,
    X_CYCLE_WORK,
    X_CYCLE_CONTEXT,
    X_CYCLE_WALK,
    X_SYM_CONTEXT,
) = range(52)
INF_D = 1 << 62  # a projection term with no admissible projected vector: any D holds
DP_INF = 255

_ONE = np.uint64(1)


@njit(cache=True)
def _popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return int((x * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(cache=True)
def _varint(buf, p, end):
    """(value, new position, status): status 0 ok, 1 need more data, 2 too long, 3 out of range."""
    v = 0
    for i in range(MAX_VARINT_BYTES):
        if p >= end:
            return 0, p, 1
        b = int(buf[p])
        p += 1
        v |= (b & 0x7F) << (7 * i)
        if b < 0x80:
            if v >= VARINT_LIMIT:
                return 0, p, 3
            return v, p, 0
    return 0, p, 2


# ---- incremental node state -------------------------------------------------------------------------------
@njit(cache=True)
def _add_in(q, qstate, cptr, cidx, m, sigma, beta, Bcols, S, fpcol, fpv):
    fpv[0] ^= fpcol[q]
    qstate[q] = 1
    S[S_w] += 1
    S[S_NFREE] -= 1
    for t in range(cptr[q], cptr[q + 1]):
        c = cidx[t]
        sigma[c] ^= 1
        if c < m:
            S[S_UNSAT] += 1 if sigma[c] else -1
    for j in range(beta.shape[0]):
        beta[j] ^= Bcols[q, j]


@njit(cache=True)
def _drop_in(q, qstate, cptr, cidx, m, sigma, beta, Bcols, S, fpcol, fpv):
    fpv[0] ^= fpcol[q]
    qstate[q] = 0
    S[S_w] -= 1
    S[S_NFREE] += 1
    for t in range(cptr[q], cptr[q + 1]):
        c = cidx[t]
        sigma[c] ^= 1
        if c < m:
            S[S_UNSAT] += 1 if sigma[c] else -1
    for j in range(beta.shape[0]):
        beta[j] ^= Bcols[q, j]


@njit(cache=True)
def _set_out(q, qstate, S):
    qstate[q] = 2
    S[S_NFREE] -= 1


@njit(cache=True)
def _unset_out(q, qstate, S):
    qstate[q] = 0
    S[S_NFREE] += 1


@njit(cache=True)
def _sig(c, m, sigma, rptr, ridx, qstate):
    """Parity of In on check c: kept up to date for the original checks, counted on demand for extra ones."""
    if c < m:
        return sigma[c]
    par = 0
    for t in range(rptr[c], rptr[c + 1]):
        if qstate[ridx[t]] == 1:
            par ^= 1
    return par


@njit(cache=True)
def _region_hit(c, rptr, ridx, qstate):
    """Layout 4: whether In meets region c (a row of rptr after the checks); an unhit region acts as an odd check."""
    for t in range(rptr[c], rptr[c + 1]):
        if qstate[ridx[t]] == 1:
            return True
    return False


@njit(cache=True)
def _cterm_odd(c, ct, ct_cls, S, rptr, ridx, qstate):
    """Layout 5: whether class term ct (row c of rptr) is an odd term at the current node.  In class context j a
    class term f of class i <= j has the known parity <f, v> = [i == j] on every v the node covers (f is congruent to
    the class row l_i modulo rowspace(H)); it is odd when <f, In> differs from that parity."""
    j = S[S_CLS]
    i = ct_cls[ct]
    if j == 0 or i > j:
        return False
    tau = 1 if i == j else 0
    par = 0
    for t in range(rptr[c], rptr[c + 1]):
        if qstate[ridx[t]] == 1:
            par ^= 1
    return par != tau


@njit(cache=True)
def _moore(delta, g):
    """Least number of vertices of a simple graph with minimum degree delta and girth at least g (saturates)."""
    r = g // 2 if g % 2 == 0 else (g - 1) // 2
    s = 0
    pw = 1
    for _ in range(r):
        s += pw
        if s > (1 << 40):
            return 1 << 40
        pw *= delta - 1
        if pw > (1 << 40):
            pw = 1 << 40
    return 2 * s if g % 2 == 0 else 1 + delta * s


@njit(cache=True)
def _cycle_dfs(
    r, j, lmax, cptr, cidx, rptr, ridx, blocked, visited, path_q, path_c, rp, mp, rank_of, rec, nrec, work, work_cap, n
):
    """Layout 5: every cycle (q_1 = r, ..., q_l; rows c_1..c_l with q_i, q_{i+1} in c_i and c_{i-1} != c_i) whose
    qubits are distinct, not blocked, l <= lmax.  Each cycle found appends (j, l, sorted ranks, padding n) to rec.
    Returns (nrec, work, status): status 0 done, 2 work cap, 3 rec full."""
    width = rec.shape[1]
    d = 1
    path_q[0] = r
    visited[r] = True
    rp[1] = cptr[r]
    mp[1] = -1
    while d >= 1:
        q = path_q[d - 1]
        if mp[d] == -1:
            found = False
            while rp[d] < cptr[q + 1]:
                c = cidx[rp[d]]
                rp[d] += 1
                if d >= 2 and c == path_c[d - 2]:
                    continue
                path_c[d - 1] = c
                mp[d] = rptr[c]
                found = True
                break
            if not found:
                visited[q] = False
                d -= 1
                continue
        c = path_c[d - 1]
        if mp[d] >= rptr[c + 1]:
            mp[d] = -1
            continue
        q2 = ridx[mp[d]]
        mp[d] += 1
        work += 1
        if work > work_cap:
            visited[:] = False
            return nrec, work, 2
        if q2 == q:
            continue
        if q2 == r:
            if d >= 2 and c != path_c[0]:
                if nrec >= rec.shape[0]:
                    visited[:] = False
                    return nrec, work, 3
                rec[nrec, 0] = j
                rec[nrec, 1] = d
                for t in range(d):
                    rec[nrec, 2 + t] = rank_of[path_q[t]]
                for t in range(d, width - 2):
                    rec[nrec, 2 + t] = n
                for a in range(3, 2 + d):  # insertion sort of the ranks
                    x = rec[nrec, a]
                    b = a - 1
                    while b >= 2 and rec[nrec, b] > x:
                        rec[nrec, b + 1] = rec[nrec, b]
                        b -= 1
                    rec[nrec, b + 1] = x
                nrec += 1
            continue
        if visited[q2] or blocked[q2] or d >= lmax:
            continue
        path_q[d] = q2
        visited[q2] = True
        d += 1
        rp[d] = cptr[q2]
        mp[d] = -1
    return nrec, work, 0


@njit(cache=True)
def _cycle_records(n, lmax, cptr, cidx, rptr, ridx, order, rank_of, qstate, syms, gens, rec, work_cap):
    """Layout 5, SPLIT_CYCLE: the orbits of <gens> on the free qubits in priority order of their best member
    (representative r_j), and for each j the cycles through r_j avoiding Out, In and the orbits before j.
    Returns (nrec, status) with the records in rec (see _cycle_dfs)."""
    uf = np.arange(n)
    for g in gens:
        for q in range(n):
            if qstate[q] != 0:
                continue
            a = q
            while uf[a] != a:
                uf[a] = uf[uf[a]]
                a = uf[a]
            b = syms[g, q]
            while uf[b] != b:
                uf[b] = uf[uf[b]]
                b = uf[b]
            if a != b:
                uf[a] = b
    orbit = np.full(n, -1, dtype=np.int64)  # orbit id of each free qubit, in priority order
    reps = np.zeros(n, dtype=np.int64)
    rootid = np.full(n, -1, dtype=np.int64)
    k = 0
    for i in range(n):
        q = order[i]
        if qstate[q] != 0:
            continue
        a = q
        while uf[a] != a:
            a = uf[a]
        if rootid[a] < 0:
            rootid[a] = k
            reps[k] = q
            k += 1
        orbit[q] = rootid[a]
    blocked = np.zeros(n, dtype=np.bool_)
    for q in range(n):
        if qstate[q] != 0:
            blocked[q] = True
    ostart = np.zeros(k + 1, dtype=np.int64)  # the members of each orbit, grouped
    for q in range(n):
        if orbit[q] >= 0:
            ostart[orbit[q] + 1] += 1
    for j in range(k):
        ostart[j + 1] += ostart[j]
    fill = ostart.copy()
    omem = np.zeros(max(ostart[k], 1), dtype=np.int64)
    for q in range(n):
        if orbit[q] >= 0:
            omem[fill[orbit[q]]] = q
            fill[orbit[q]] += 1
    visited = np.zeros(n, dtype=np.bool_)
    path_q = np.zeros(lmax + 2, dtype=np.int64)
    path_c = np.zeros(lmax + 2, dtype=np.int64)
    rp = np.zeros(lmax + 2, dtype=np.int64)
    mp = np.zeros(lmax + 2, dtype=np.int64)
    nrec = 0
    work = 0
    for j in range(k):
        nrec, work, st = _cycle_dfs(
            reps[j],
            j,
            lmax,
            cptr,
            cidx,
            rptr,
            ridx,
            blocked,
            visited,
            path_q,
            path_c,
            rp,
            mp,
            rank_of,
            rec,
            nrec,
            work,
            work_cap,
            n,
        )
        if st != 0:
            return nrec, st
        for t in range(ostart[j], ostart[j + 1]):  # orbit j is excluded for the later representatives
            blocked[omem[t]] = True
    return nrec, 0


@njit(cache=True)
def _enter(qstate, beta, wit, S):
    """Automatic closure rules R1-R4 at the current node."""
    S[S_NODES] += 1
    w = S[S_w]
    W = S[S_W]
    if w > W:
        return E_CLOSED
    if S[S_UNSAT] == 0:
        if w > 0:
            for j in range(beta.shape[0]):
                if beta[j] != 0:
                    k = 0
                    for q in range(qstate.shape[0]):
                        if qstate[q] == 1:
                            wit[k] = q
                            k += 1
                    S[S_WITLEN] = k
                    return E_FAILED
            return E_CLOSED
        if S[S_NFREE] == 0:
            return E_CLOSED
        return E_OPEN
    if w == W:
        return E_CLOSED
    return E_OPEN


@njit(cache=True)
def _ascend(qstate, cptr, cidx, m, sigma, beta, Bcols, f_type, f_off, f_k, f_i, pool, wit, S, fpcol, fpv):
    """Leave the current (closed) child and enter the next open one.  Returns E_OPEN (mode M_REC),
    E_FAILED (mode M_ABORT) or E_CLOSED when the whole tree is closed (mode M_END)."""
    while True:
        d = S[S_DEPTH]
        if d == 0:
            S[S_MODE] = M_END
            return E_CLOSED
        d -= 1
        i = f_i[d]
        k = f_k[d]
        off = f_off[d]
        ft = f_type[d]
        nxt = i + 1 < k
        if ft == FR_CHECK:
            if i >= 0:
                _drop_in(pool[off + i], qstate, cptr, cidx, m, sigma, beta, Bcols, S, fpcol, fpv)
                if nxt:
                    _set_out(pool[off + i], qstate, S)
            if nxt:
                _add_in(pool[off + i + 1], qstate, cptr, cidx, m, sigma, beta, Bcols, S, fpcol, fpv)
            else:
                for j in range(i):
                    _unset_out(pool[off + j], qstate, S)
        elif ft == FR_QUBIT:
            q = pool[off]
            if i == -1:
                _add_in(q, qstate, cptr, cidx, m, sigma, beta, Bcols, S, fpcol, fpv)
            elif i == 0:
                _drop_in(q, qstate, cptr, cidx, m, sigma, beta, Bcols, S, fpcol, fpv)
                _set_out(q, qstate, S)
            else:
                _unset_out(q, qstate, S)
        elif ft == FR_SYM:
            # pool[off] = r; pool[off+1 .. off+r+1] = member offsets; members follow, representative first
            r = k
            base = off + 2 + r
            if i >= 0:
                _drop_in(pool[base + pool[off + 1 + i]], qstate, cptr, cidx, m, sigma, beta, Bcols, S, fpcol, fpv)
                if nxt:
                    for t in range(pool[off + 1 + i], pool[off + 2 + i]):
                        _set_out(pool[base + t], qstate, S)
            if nxt:
                _add_in(pool[base + pool[off + 2 + i]], qstate, cptr, cidx, m, sigma, beta, Bcols, S, fpcol, fpv)
            else:
                for t in range(pool[off + 1], pool[off + 1 + max(i, 0)]):
                    _unset_out(pool[base + t], qstate, S)
        elif ft == FR_CLASS:
            # layout 5: child i (0-based) has class context i + 1; nothing else changes
            if nxt:
                S[S_CLS] = i + 2
            else:
                S[S_CLS] = 0
        else:
            # FR_CYCLE, layout 5: pool[off] = K children, pool[off+1] / pool[off+2] the cycle-length and
            # non-canonical contexts before the split, pool[off+3] the non-canonical context of the children,
            # pool[off+4 .. off+4+K] child offsets, the children's qubits from off+5+K
            base = off + 5 + k
            if i >= 0:
                for t in range(pool[off + 4 + i], pool[off + 5 + i]):
                    _drop_in(pool[base + t], qstate, cptr, cidx, m, sigma, beta, Bcols, S, fpcol, fpv)
            if nxt:
                for t in range(pool[off + 5 + i], pool[off + 6 + i]):
                    _add_in(pool[base + t], qstate, cptr, cidx, m, sigma, beta, Bcols, S, fpcol, fpv)
                S[S_GIRTH] = pool[off + 6 + i] - pool[off + 5 + i]
                S[S_NONCANON] = pool[off + 3]
            else:
                S[S_GIRTH] = pool[off + 1]
                S[S_NONCANON] = pool[off + 2]
        if not nxt:
            S[S_DEPTH] = d
            S[S_POOL] = off
            continue
        f_i[d] = i + 1
        e = _enter(qstate, beta, wit, S)
        if e == E_OPEN:
            S[S_MODE] = M_REC
            return E_OPEN
        if e == E_FAILED:
            S[S_MODE] = M_ABORT
            return E_FAILED


@njit(cache=True)
def _reset(W, qstate, sigma, beta, S, fpv):
    fpv[0] = 0
    n = qstate.shape[0]
    for q in range(n):
        qstate[q] = 0
    for c in range(sigma.shape[0]):
        sigma[c] = 0
    for j in range(beta.shape[0]):
        beta[j] = 0
    S[S_W] = W
    S[S_w] = 0
    S[S_NFREE] = n
    S[S_UNSAT] = 0
    S[S_DEPTH] = 0
    S[S_POOL] = 0
    S[S_NODES] = 0
    S[S_CLS] = 0
    S[S_GIRTH] = 0
    S[S_NONCANON] = 0
    S[S_CYCREADY] = 0


# ---- affine space V = {v : Hv = 0, v = 1 on In, 0 on Out} --------------------------------------------------
@njit(cache=True)
def _affine(qstate, Hpk, Bcols):
    """Returns (consistent, v0 packed, kernel basis packed (kappa x nw), B v0, B k rows)."""
    n = qstate.shape[0]
    m, nw = Hpk.shape
    nb = Bcols.shape[1]
    Fm = np.zeros(nw, dtype=np.uint64)
    Im = np.zeros(nw, dtype=np.uint64)
    for q in range(n):
        if qstate[q] == 0:
            Fm[q >> 6] |= _ONE << np.uint64(q & 63)
        elif qstate[q] == 1:
            Im[q >> 6] |= _ONE << np.uint64(q & 63)
    A = np.zeros((m, nw), dtype=np.uint64)
    rhs = np.zeros(m, dtype=np.uint8)
    for r in range(m):
        par = 0
        for j in range(nw):
            A[r, j] = Hpk[r, j] & Fm[j]
            par += _popcount(Hpk[r, j] & Im[j])
        rhs[r] = par & 1
    piv_col = np.full(m, -1, dtype=np.int64)
    is_piv = np.zeros(n, dtype=np.uint8)
    rank = 0
    for col in range(n):
        if qstate[col] != 0:
            continue
        wj = col >> 6
        bit = _ONE << np.uint64(col & 63)
        p = -1
        for r in range(rank, m):
            if A[r, wj] & bit:
                p = r
                break
        if p < 0:
            continue
        if p != rank:
            for j in range(nw):
                tmp = A[p, j]
                A[p, j] = A[rank, j]
                A[rank, j] = tmp
            tb = rhs[p]
            rhs[p] = rhs[rank]
            rhs[rank] = tb
        for r in range(m):
            if r != rank and (A[r, wj] & bit):
                for j in range(nw):
                    A[r, j] ^= A[rank, j]
                rhs[r] ^= rhs[rank]
        piv_col[rank] = col
        is_piv[col] = 1
        rank += 1
    for r in range(rank, m):
        if rhs[r]:
            return (
                False,
                Im,
                np.zeros((0, nw), dtype=np.uint64),
                np.zeros(nb, dtype=np.uint64),
                np.zeros((0, nb), dtype=np.uint64),
            )
    v0 = Im.copy()
    for r in range(rank):
        if rhs[r]:
            c = piv_col[r]
            v0[c >> 6] |= _ONE << np.uint64(c & 63)
    kappa = 0
    for q in range(n):
        if qstate[q] == 0 and not is_piv[q]:
            kappa += 1
    K = np.zeros((kappa, nw), dtype=np.uint64)
    i = 0
    for f in range(n):
        if qstate[f] != 0 or is_piv[f]:
            continue
        K[i, f >> 6] |= _ONE << np.uint64(f & 63)
        wf = f >> 6
        bf = _ONE << np.uint64(f & 63)
        for r in range(rank):
            if A[r, wf] & bf:
                c = piv_col[r]
                K[i, c >> 6] |= _ONE << np.uint64(c & 63)
        i += 1
    bv0 = np.zeros(nb, dtype=np.uint64)
    bK = np.zeros((kappa, nb), dtype=np.uint64)
    for q in range(n):
        wq = q >> 6
        bq = _ONE << np.uint64(q & 63)
        if v0[wq] & bq:
            for j in range(nb):
                bv0[j] ^= Bcols[q, j]
        for t in range(kappa):
            if K[t, wq] & bq:
                for j in range(nb):
                    bK[t, j] ^= Bcols[q, j]
    return True, v0, K, bv0, bK


# ---- CLOSE_TAIL ------------------------------------------------------------------------------------------------
@njit(cache=True)
def _tail_exists(c, b, qstate, rptr, ridx, cptr, cidx, sigma, unsat, fpcol, fpv, fp_sorted, fp_q, rowmark, S):
    """Is there C within the free qubits, 1 <= |C| <= b (b <= 2), with H C = sigma?  Every such C meets free(c) in
    exactly one qubit q1.  C = {q1}: column q1 equals sigma.  C = {q1, q2}: column q2 equals sigma + column q1; its
    candidates come from the linear fingerprints (equal vectors have equal fingerprints) and are checked row by row."""
    n = qstate.shape[0]
    for t in range(rptr[c], rptr[c + 1]):
        q1 = ridx[t]
        if qstate[q1] != 0:
            continue
        if cptr[q1 + 1] - cptr[q1] == unsat:
            same = True
            for u in range(cptr[q1], cptr[q1 + 1]):
                if sigma[cidx[u]] == 0:
                    same = False
                    break
            if same:
                return True
        if b < 2:
            continue
        target = fpv[0] ^ fpcol[q1]
        lo = 0
        hi = n
        while lo < hi:
            mid = (lo + hi) // 2
            if fp_sorted[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        k = lo
        while k < n and fp_sorted[k] == target:
            q2 = fp_q[k]
            k += 1
            if q2 == q1 or qstate[q2] != 0:
                continue
            S[S_STAMP] += 1
            st = S[S_STAMP]
            d = 0
            for u in range(cptr[q1], cptr[q1 + 1]):
                rowmark[cidx[u]] = st
                d += 1
            for u in range(cptr[q2], cptr[q2 + 1]):
                r = cidx[u]
                if rowmark[r] == st:
                    rowmark[r] = -1
                    d -= 1
                else:
                    rowmark[r] = st
                    d += 1
            if d != unsat:
                continue
            ok = True
            for u in range(cptr[q1], cptr[q1 + 1]):
                if rowmark[cidx[u]] == st and sigma[cidx[u]] == 0:
                    ok = False
            for u in range(cptr[q2], cptr[q2 + 1]):
                if rowmark[cidx[u]] == st and sigma[cidx[u]] == 0:
                    ok = False
            if ok:
                return True
    return False


# ---- CLOSE_DP --------------------------------------------------------------------------------------------------
@njit(cache=True)
def _dp_close(qstate, mode, b, dp_order, dptr, didx, dcptr, dcidx, lptr, lidx, lmark):
    """(code, mu): code 1 = a query is wider than MAX_DP_WIDTH, 2 = the work exceeds MAX_DP_WORK (both decided before
    any table is filled), 0 = computed; mu = the least query value (DP_INF = no solution), computed until it is <= b.
    Tables are indexed by the parity bits of the active rows in slot order; a row takes the top slot when its first
    free qubit comes, and leaves (keeping the half of the table whose bit equals its target) after its last one."""
    n = qstate.shape[0]
    fpos = np.full(n, -1, dtype=np.int64)
    flist = np.zeros(n + 1, dtype=np.int64)
    t = 0
    for i in range(n):
        q = dp_order[i]
        if qstate[q] == 0:
            fpos[q] = t
            flist[t] = q
            t += 1
    nD = dptr.shape[0] - 1
    ra = np.zeros(nD + 1, dtype=np.int64)
    re = np.zeros(nD + 1, dtype=np.int64)
    rt = np.zeros(nD + 1, dtype=np.int64)
    for r in range(nD):
        tau = 0
        a = t
        e = -1
        for u in range(dptr[r], dptr[r + 1]):
            q = didx[u]
            s = qstate[q]
            if s == 1:
                tau ^= 1
            elif s == 0:
                j = fpos[q]
                if j < a:
                    a = j
                if j > e:
                    e = j
        rt[r] = tau
        ra[r] = a
        re[r] = e
        if e < 0 and tau == 1:
            return 0, DP_INF  # no query has a solution
    diff = np.zeros(t + 2, dtype=np.int64)
    for r in range(nD):
        if re[r] >= 0:
            diff[ra[r]] += 1
            diff[re[r] + 1] -= 1
    wD = np.zeros(t + 1, dtype=np.int64)
    cur = 0
    for j in range(t):
        cur += diff[j]
        wD[j] = cur
    nq = 1 if mode == 0 else lptr.shape[0] - 1
    qa = np.full(nq, -1, dtype=np.int64)  # span of the query's logical row (-1: none)
    qe = np.full(nq, -1, dtype=np.int64)
    qt = np.zeros(nq, dtype=np.int64)
    feas = np.ones(nq, dtype=np.uint8)
    if mode == 1:
        for i in range(nq):
            tau = 1
            a = t
            e = -1
            for u in range(lptr[i], lptr[i + 1]):
                q = lidx[u]
                s = qstate[q]
                if s == 1:
                    tau ^= 1
                elif s == 0:
                    j = fpos[q]
                    if j < a:
                        a = j
                    if j > e:
                        e = j
            if e < 0:
                if tau == 1:
                    feas[i] = 0
            else:
                qa[i] = a
                qe[i] = e
                qt[i] = tau
    maxw = np.zeros(nq, dtype=np.int64)
    for i in range(nq):
        if feas[i] == 0:
            continue
        mx = 0
        for j in range(t):
            w = wD[j]
            if qa[i] >= 0 and qa[i] <= j and j <= qe[i]:
                w += 1
            if w > mx:
                mx = w
        if mx > MAX_DP_WIDTH:
            return 1, 0
        maxw[i] = mx
    work = 0
    for i in range(nq):
        if feas[i] == 0:
            continue
        for j in range(t):
            w = wD[j]
            if qa[i] >= 0 and qa[i] <= j and j <= qe[i]:
                w += 1
            work += 1 << w
            if work > MAX_DP_WORK:
                return 2, 0
    # rows starting / ending at each position
    sptr = np.zeros(t + 2, dtype=np.int64)
    eptr = np.zeros(t + 2, dtype=np.int64)
    for r in range(nD):
        if re[r] >= 0:
            sptr[ra[r] + 1] += 1
            eptr[re[r] + 1] += 1
    for j in range(t + 1):
        sptr[j + 1] += sptr[j]
        eptr[j + 1] += eptr[j]
    slist = np.zeros(sptr[t + 1] + 1, dtype=np.int64)
    elist = np.zeros(eptr[t + 1] + 1, dtype=np.int64)
    sfill = sptr.copy()
    efill = eptr.copy()
    for r in range(nD):
        if re[r] >= 0:
            slist[sfill[ra[r]]] = r
            sfill[ra[r]] += 1
            elist[efill[re[r]]] = r
            efill[re[r]] += 1
    slot_of = np.full(nD + 1, -1, dtype=np.int64)  # row nD stands for the query's logical row
    slot_row = np.zeros(MAX_DP_WIDTH + 2, dtype=np.int64)
    best = DP_INF
    for i in range(nq):
        if feas[i] == 0:
            continue
        has_l = qa[i] >= 0
        if has_l:
            for u in range(lptr[i], lptr[i + 1]):
                lmark[lidx[u]] = 1
            rt[nD] = qt[i]
        T = np.empty(1 << maxw[i], dtype=np.uint8)
        T[0] = 0
        size = 1
        cur = 0
        for j in range(t):
            nstart = sptr[j + 1] - sptr[j]
            if has_l and qa[i] == j:
                nstart += 1
            for k in range(nstart):
                r = slist[sptr[j] + k] if k < sptr[j + 1] - sptr[j] else nD
                slot_of[r] = cur
                slot_row[cur] = r
                for x in range(size, 2 * size):
                    T[x] = DP_INF
                size *= 2
                cur += 1
            q = flist[j]
            mask = 0
            for u in range(dcptr[q], dcptr[q + 1]):
                mask |= 1 << slot_of[dcidx[u]]
            if has_l and lmark[q] == 1:
                mask |= 1 << slot_of[nD]
            if mask != 0:
                for x in range(size):
                    y = x ^ mask
                    if x < y:
                        a0 = np.int64(T[x])
                        b0 = np.int64(T[y])
                        ta = b0 + 1 if b0 < DP_INF else DP_INF
                        tb = a0 + 1 if a0 < DP_INF else DP_INF
                        if ta < a0:
                            T[x] = ta
                        if tb < b0:
                            T[y] = tb
            nend = eptr[j + 1] - eptr[j]
            if has_l and qe[i] == j:
                nend += 1
            for k in range(nend):
                r = elist[eptr[j] + k] if k < eptr[j + 1] - eptr[j] else nD
                s = slot_of[r]
                tau = rt[r]
                half = size >> 1
                low = (1 << s) - 1
                for x in range(half):
                    src = ((x >> s) << (s + 1)) | (tau << s) | (x & low)
                    T[x] = T[src]
                size = half
                for kk in range(s, cur - 1):
                    slot_row[kk] = slot_row[kk + 1]
                    slot_of[slot_row[kk]] = kk
                cur -= 1
                slot_of[r] = -1
        if has_l:
            for u in range(lptr[i], lptr[i + 1]):
                lmark[lidx[u]] = 0
        if T[0] < best:
            best = T[0]
        if best <= b:
            return 0, best
    return 0, best


# ---- main state machine ------------------------------------------------------------------------------------
@njit(cache=True)
def _step(
    buf,
    pos,
    end,
    n,
    m,
    rptr,
    ridx,
    cptr,
    cidx,
    rank_of,
    order,
    syms,
    Bcols,
    Hpk,
    qstate,
    sigma,
    beta,
    f_type,
    f_off,
    f_k,
    f_i,
    pool,
    qmark,
    cmark,
    acc,
    scratch,
    scratch2,
    uf,
    wit,
    S,
    gptr,
    gidx,
    gmark,
    tog,
    rtog,
    fpcol,
    fpv,
    fp_sorted,
    fp_q,
    dp_on,
    dp_order,
    dptr,
    didx,
    dcptr,
    dcidx,
    lptr,
    lidx,
    lmark,
    ver,
    ct_cls,
    pt_cls,
    pt_D,
    colw,
    sym_rowperm,
    sym_classpres,
    cyc_ptr,
    cyc_idx,
    ncls,
):
    m_all = rptr.shape[0] - 1  # checks (original and extra), the layout-4 regions, the layout-5 class terms
    m_reg = m_all - S[S_NCT]  # class terms: m_reg .. m_all - 1
    m_tot = m_reg - S[S_NREG]  # regions: m_tot .. m_reg - 1
    T = syms.shape[0]
    nG = gptr.shape[0] - 1
    while True:
        mode = S[S_MODE]
        rec = pos
        if pos >= end:
            return R_NEED_DATA, pos
        op = int(buf[pos])
        p = pos + 1
        if mode == M_LEVEL:
            if op != OP_LEVEL:
                S[S_REASON] = X_EXPECTED_LEVEL
                return R_REJECT, rec
            W, p, st = _varint(buf, p, end)
            if st == 1:
                return R_NEED_DATA, rec
            if st != 0:
                S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                return R_REJECT, rec
            if W > n:
                S[S_REASON] = X_LEVEL_RANGE
                return R_REJECT, rec
            _reset(W, qstate, sigma, beta, S, fpv)
            e = _enter(qstate, beta, wit, S)
            if e == E_OPEN:
                S[S_MODE] = M_REC
            elif e == E_FAILED:
                S[S_MODE] = M_ABORT
            else:
                S[S_MODE] = M_END
            S[S_EV] = EV_START
            S[S_EVW] = W
            return R_EVENT, p
        if mode == M_END or mode == M_ABORT:
            if op == OP_ABORT:
                S[S_MODE] = M_LEVEL
                S[S_EV] = EV_FAILED_END if mode == M_ABORT else EV_ABORTED
                return R_EVENT, p
            if mode == M_END and op == OP_END:
                S[S_MODE] = M_LEVEL
                S[S_EV] = EV_PROVED
                return R_EVENT, p
            S[S_REASON] = X_EXPECTED_END if mode == M_END else X_EXPECTED_ABORT
            return R_REJECT, rec
        # mode M_REC: one record for the current open node
        W = S[S_W]
        w = S[S_w]
        if op == OP_ABORT:
            S[S_MODE] = M_LEVEL
            S[S_EV] = EV_ABORTED
            return R_EVENT, p
        if ver < 2 and op >= OP_CLOSE_STAB and op <= OP_CLOSE_DP:
            S[S_REASON] = X_UNEXPECTED_OP
            return R_REJECT, rec
        if ver < 5 and (op == OP_SPLIT_CLASS or op == OP_SPLIT_CYCLE or op == OP_CLOSE_PROJ or op == OP_CLOSE_CYCLE):
            S[S_REASON] = X_UNEXPECTED_OP
            return R_REJECT, rec
        if op == OP_SPLIT_CHECK or op == OP_SPLIT_CHECK_ORD:
            c, p, st = _varint(buf, p, end)
            if st == 1:
                return R_NEED_DATA, rec
            if st != 0:
                S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                return R_REJECT, rec
            k = 0
            if op == OP_SPLIT_CHECK_ORD:
                k, p, st = _varint(buf, p, end)
                if st == 1:
                    return R_NEED_DATA, rec
                if st != 0:
                    S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                    return R_REJECT, rec
                if k > n:
                    S[S_REASON] = X_SPLIT_ORDER
                    return R_REJECT, rec
                for j in range(k):
                    v, p, st = _varint(buf, p, end)
                    if st == 1:
                        return R_NEED_DATA, rec
                    if st != 0:
                        S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                        return R_REJECT, rec
                    scratch[j] = v
            if c >= m_all:
                S[S_REASON] = X_CHECK_RANGE
                return R_REJECT, rec
            if c < m_tot:
                if _sig(c, m, sigma, rptr, ridx, qstate) == 0:
                    S[S_REASON] = X_SPLIT_CHECK_SAT
                    return R_REJECT, rec
            elif c < m_reg:
                if _region_hit(c, rptr, ridx, qstate):
                    S[S_REASON] = X_REGION_HIT
                    return R_REJECT, rec
            elif not _cterm_odd(c, c - m_reg, ct_cls, S, rptr, ridx, qstate):
                S[S_REASON] = X_CLASS_TERM
                return R_REJECT, rec
            nfree = 0
            for t in range(rptr[c], rptr[c + 1]):
                if qstate[ridx[t]] == 0:
                    nfree += 1
            if op == OP_SPLIT_CHECK_ORD:
                if k != nfree:
                    S[S_REASON] = X_SPLIT_ORDER
                    return R_REJECT, rec
                S[S_STAMP] += 1
                stamp = S[S_STAMP]
                for t in range(rptr[c], rptr[c + 1]):
                    if qstate[ridx[t]] == 0:
                        qmark[ridx[t]] = stamp
                for j in range(k):
                    a = scratch[j]
                    if a >= n or qmark[a] != stamp:
                        S[S_REASON] = X_SPLIT_ORDER
                        return R_REJECT, rec
                    qmark[a] = 0
            top = S[S_POOL]
            if top + nfree > pool.shape[0]:
                S[S_POOLNEED] = top + nfree
                return R_NEED_POOL, rec
            if op == OP_SPLIT_CHECK_ORD:
                for j in range(k):
                    pool[top + j] = scratch[j]
            else:
                j = 0
                for t in range(rptr[c], rptr[c + 1]):
                    if qstate[ridx[t]] == 0:
                        pool[top + j] = ridx[t]
                        j += 1
            d = S[S_DEPTH]
            f_type[d] = FR_CHECK
            f_off[d] = top
            f_k[d] = nfree
            f_i[d] = -1
            S[S_DEPTH] = d + 1
            S[S_POOL] = top + nfree
        elif op == OP_SPLIT_QUBIT:
            q, p, st = _varint(buf, p, end)
            if st == 1:
                return R_NEED_DATA, rec
            if st != 0:
                S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                return R_REJECT, rec
            if q >= n or qstate[q] != 0:
                S[S_REASON] = X_SPLIT_QUBIT
                return R_REJECT, rec
            top = S[S_POOL]
            if top + 1 > pool.shape[0]:
                S[S_POOLNEED] = top + 1
                return R_NEED_POOL, rec
            pool[top] = q
            d = S[S_DEPTH]
            f_type[d] = FR_QUBIT
            f_off[d] = top
            f_k[d] = 2
            f_i[d] = -1
            S[S_DEPTH] = d + 1
            S[S_POOL] = top + 1
        elif op == OP_SPLIT_SYM:
            t, p, st = _varint(buf, p, end)
            if st == 1:
                return R_NEED_DATA, rec
            if st != 0:
                S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                return R_REJECT, rec
            if t > MAX_SYMS:
                S[S_REASON] = X_SYM_COUNT
                return R_REJECT, rec
            for j in range(t):
                g, p, st = _varint(buf, p, end)
                if st == 1:
                    return R_NEED_DATA, rec
                if st != 0:
                    S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                    return R_REJECT, rec
                scratch[j] = g
            for j in range(t):
                if scratch[j] >= T:
                    S[S_REASON] = X_SYM_RANGE
                    return R_REJECT, rec
            for j in range(t):  # layout 5: class and cycle-length contexts need stronger symmetries
                g = scratch[j]
                if (S[S_CLS] != 0 and sym_classpres[g] == 0) or (S[S_GIRTH] != 0 and sym_rowperm[g] == 0):
                    S[S_REASON] = X_SYM_CONTEXT
                    return R_REJECT, rec
            for j in range(t):
                g = scratch[j]
                for q in range(n):
                    s = qstate[q]
                    if s != 0 and qstate[syms[g, q]] != s:
                        S[S_REASON] = X_SYM_MOVES
                        return R_REJECT, rec
            nf = S[S_NFREE]
            top = S[S_POOL]
            need = top + 2 + nf + nf + 1
            if need > pool.shape[0]:
                S[S_POOLNEED] = need
                return R_NEED_POOL, rec
            for q in range(n):
                uf[q] = q
            for j in range(t):
                g = scratch[j]
                for q in range(n):
                    if qstate[q] != 0:
                        continue
                    a = q
                    while uf[a] != a:
                        uf[a] = uf[uf[a]]
                        a = uf[a]
                    b = syms[g, q]
                    while uf[b] != b:
                        uf[b] = uf[uf[b]]
                        b = uf[b]
                    if a != b:
                        uf[a] = b
            # orbit ids in priority order of their best member; scratch2[root] = orbit id + 1
            r = 0
            for i in range(n):
                q = order[i]
                if qstate[q] != 0:
                    continue
                a = q
                while uf[a] != a:
                    a = uf[a]
                scratch2[a] = 0
            for i in range(n):
                q = order[i]
                if qstate[q] != 0:
                    continue
                a = q
                while uf[a] != a:
                    a = uf[a]
                if scratch2[a] == 0:
                    r += 1
                    scratch2[a] = r
            # layout: pool[top] = r, pool[top+1 .. top+r+1] = offsets, members from top+2+r
            base = top + 2 + r
            for i in range(r + 1):
                pool[top + 1 + i] = 0
            for q in range(n):
                if qstate[q] != 0:
                    continue
                a = q
                while uf[a] != a:
                    a = uf[a]
                pool[top + 1 + scratch2[a]] += 1
            for i in range(r):
                pool[top + 2 + i] += pool[top + 1 + i]
            # fill in priority order so each orbit starts with its representative; acc counts the fill
            for i in range(r):
                acc[i] = pool[top + 1 + i]
            for i in range(n):
                q = order[i]
                if qstate[q] != 0:
                    continue
                a = q
                while uf[a] != a:
                    a = uf[a]
                o = scratch2[a] - 1
                pool[base + acc[o]] = q
                acc[o] += 1
            for i in range(r):
                acc[i] = 0
            pool[top] = r
            d = S[S_DEPTH]
            f_type[d] = FR_SYM
            f_off[d] = top
            f_k[d] = r
            f_i[d] = -1
            S[S_DEPTH] = d + 1
            S[S_POOL] = base + nf
        elif op == OP_CLOSE_PACK or op == OP_CLOSE_LP:
            D = 1
            if op == OP_CLOSE_LP:
                D, p, st = _varint(buf, p, end)
                if st == 1:
                    return R_NEED_DATA, rec
                if st != 0:
                    S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                    return R_REJECT, rec
            h, p, st = _varint(buf, p, end)
            if st == 1:
                return R_NEED_DATA, rec
            if st != 0:
                S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                return R_REJECT, rec
            if h < 1 or h > m_all:
                S[S_REASON] = X_CLOSE_CHECKS
                return R_REJECT, rec
            for j in range(h):
                c, p, st = _varint(buf, p, end)
                if st == 1:
                    return R_NEED_DATA, rec
                if st != 0:
                    S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                    return R_REJECT, rec
                scratch[j] = c
                y = 1
                if op == OP_CLOSE_LP:
                    y, p, st = _varint(buf, p, end)
                    if st == 1:
                        return R_NEED_DATA, rec
                    if st != 0:
                        S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                        return R_REJECT, rec
                scratch2[j] = y
            if D < 1 or D > MAX_LP_VALUE:
                S[S_REASON] = X_LP_VALUE
                return R_REJECT, rec
            total = 0
            S[S_STAMP] += 1
            stamp = S[S_STAMP]
            for j in range(h):
                c = scratch[j]
                if c >= m_all:
                    S[S_REASON] = X_CHECK_RANGE
                    return R_REJECT, rec
                if scratch2[j] < 1 or scratch2[j] > MAX_LP_VALUE:
                    S[S_REASON] = X_LP_VALUE
                    return R_REJECT, rec
                if cmark[c] == stamp:
                    S[S_REASON] = X_CLOSE_CHECKS
                    return R_REJECT, rec
                cmark[c] = stamp
                if c < m_tot:
                    if _sig(c, m, sigma, rptr, ridx, qstate) == 0:
                        S[S_REASON] = X_CLOSE_SAT
                        return R_REJECT, rec
                elif c < m_reg:
                    if _region_hit(c, rptr, ridx, qstate):
                        S[S_REASON] = X_REGION_HIT
                        return R_REJECT, rec
                elif not _cterm_odd(c, c - m_reg, ct_cls, S, rptr, ridx, qstate):
                    S[S_REASON] = X_CLASS_TERM
                    return R_REJECT, rec
                total += scratch2[j]
            over = False
            for j in range(h):
                c = scratch[j]
                y = scratch2[j]
                for t in range(rptr[c], rptr[c + 1]):
                    q = ridx[t]
                    if qstate[q] != 0:
                        continue
                    if qmark[q] != stamp:
                        qmark[q] = stamp
                        acc[q] = 0
                    acc[q] += y
                    if acc[q] > D:
                        over = True
            if over:
                S[S_REASON] = X_CLOSE_OVERLAP
                return R_REJECT, rec
            if w + (total + D - 1) // D <= W:
                S[S_REASON] = X_CLOSE_BOUND
                return R_REJECT, rec
        elif op == OP_CLOSE_LIN or op == OP_CLOSE_ENUM:
            ok, v0, K, bv0, bK = _affine(qstate, Hpk, Bcols)
            if ok:
                kappa = K.shape[0]
                nb = bv0.shape[0]
                if op == OP_CLOSE_LIN:
                    for j in range(nb):
                        if bv0[j] != 0:
                            S[S_REASON] = X_CLOSE_LIN
                            return R_REJECT, rec
                    for t in range(kappa):
                        for j in range(nb):
                            if bK[t, j] != 0:
                                S[S_REASON] = X_CLOSE_LIN
                                return R_REJECT, rec
                else:
                    if kappa > MAX_ENUM_DIM:
                        S[S_REASON] = X_ENUM_DIM
                        return R_REJECT, rec
                    v = v0.copy()
                    b = bv0.copy()
                    nw = v.shape[0]
                    for i in range(1 << kappa):
                        if i:
                            tz = 0
                            while not (i >> tz) & 1:
                                tz += 1
                            for j in range(nw):
                                v[j] ^= K[tz, j]
                            for j in range(nb):
                                b[j] ^= bK[tz, j]
                        wt = 0
                        for j in range(nw):
                            wt += _popcount(v[j])
                        if wt > W:
                            continue
                        nontriv = False
                        for j in range(nb):
                            if b[j] != 0:
                                nontriv = True
                        if nontriv:
                            kk = 0
                            for q in range(n):
                                if (v[q >> 6] >> np.uint64(q & 63)) & _ONE:
                                    wit[kk] = q
                                    kk += 1
                            S[S_WITLEN] = kk
                            S[S_MODE] = M_ABORT
                            S[S_EV] = EV_FAILED
                            return R_EVENT, p
        elif op == OP_CLOSE_STAB:
            k, p, st = _varint(buf, p, end)
            if st == 1:
                return R_NEED_DATA, rec
            if st != 0:
                S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                return R_REJECT, rec
            if k < 1 or k > MAX_STAB_ROWS:
                S[S_REASON] = X_STAB_ROWS
                return R_REJECT, rec
            for j in range(k):
                v, p, st = _varint(buf, p, end)
                if st == 1:
                    return R_NEED_DATA, rec
                if st != 0:
                    S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                    return R_REJECT, rec
                scratch[j] = v
            S[S_STAMP] += 1
            stamp = S[S_STAMP]
            for j in range(k):
                g = scratch[j]
                if g >= nG or gmark[g] == stamp:
                    S[S_REASON] = X_STAB_ROWS
                    return R_REJECT, rec
                gmark[g] = stamp
            for j in range(k):
                g = scratch[j]
                for u in range(gptr[g], gptr[g + 1]):
                    tog[gidx[u]] ^= 1
            size = 0
            inside = 0
            top = -1  # highest-priority qubit of g (layout 3 equality case)
            for j in range(k):
                g = scratch[j]
                for u in range(gptr[g], gptr[g + 1]):
                    q = gidx[u]
                    if tog[q] == 1:
                        size += 1
                        if qstate[q] == 1:
                            inside += 1
                        if top < 0 or rank_of[q] < rank_of[top]:
                            top = q
                        tog[q] = 0
            if 2 * inside < size or (
                2 * inside == size and (ver < 3 or size == 0 or qstate[top] == 1 or S[S_NONCANON] != 0)
            ):
                S[S_REASON] = X_STAB_BOUND
                return R_REJECT, rec
        elif op == OP_CLOSE_SUBSET:
            k, p, st = _varint(buf, p, end)
            if st == 1:
                return R_NEED_DATA, rec
            if st != 0:
                S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                return R_REJECT, rec
            if k < 1 or k > n:
                S[S_REASON] = X_SUBSET_QUBITS
                return R_REJECT, rec
            for j in range(k):
                v, p, st = _varint(buf, p, end)
                if st == 1:
                    return R_NEED_DATA, rec
                if st != 0:
                    S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                    return R_REJECT, rec
                scratch[j] = v
            S[S_STAMP] += 1
            stamp = S[S_STAMP]
            for j in range(k):
                q = scratch[j]
                if q >= n or qstate[q] != 1 or qmark[q] == stamp:
                    S[S_REASON] = X_SUBSET_QUBITS
                    return R_REJECT, rec
                qmark[q] = stamp
            if k >= w:
                S[S_REASON] = X_SUBSET_QUBITS
                return R_REJECT, rec
            for j in range(k):
                q = scratch[j]
                for u in range(cptr[q], cptr[q + 1]):
                    rtog[cidx[u]] ^= 1
            nonzero = False
            for j in range(k):
                q = scratch[j]
                for u in range(cptr[q], cptr[q + 1]):
                    if rtog[cidx[u]] == 1:
                        nonzero = True
                        rtog[cidx[u]] = 0
            if nonzero:
                S[S_REASON] = X_SUBSET_SYNDROME
                return R_REJECT, rec
        elif op == OP_CLOSE_TAIL:
            c, p, st = _varint(buf, p, end)
            if st == 1:
                return R_NEED_DATA, rec
            if st != 0:
                S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                return R_REJECT, rec
            if c >= m_tot:
                S[S_REASON] = X_CHECK_RANGE
                return R_REJECT, rec
            if _sig(c, m, sigma, rptr, ridx, qstate) == 0:
                S[S_REASON] = X_TAIL_CHECK
                return R_REJECT, rec
            if W - w > MAX_TAIL:
                S[S_REASON] = X_TAIL_BUDGET
                return R_REJECT, rec
            if _tail_exists(
                c, W - w, qstate, rptr, ridx, cptr, cidx, sigma, S[S_UNSAT], fpcol, fpv, fp_sorted, fp_q, cmark, S
            ):
                S[S_REASON] = X_TAIL_COMPLETION
                return R_REJECT, rec
        elif op == OP_CLOSE_DP:
            mode, p, st = _varint(buf, p, end)
            if st == 1:
                return R_NEED_DATA, rec
            if st != 0:
                S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                return R_REJECT, rec
            if dp_on == 0:
                S[S_REASON] = X_DP_ABSENT
                return R_REJECT, rec
            if mode > 1 or (mode == 1 and lptr.shape[0] == 1):
                S[S_REASON] = X_DP_MODE
                return R_REJECT, rec
            if W - w > MAX_DP_BUDGET:
                S[S_REASON] = X_DP_BUDGET
                return R_REJECT, rec
            code, mu = _dp_close(qstate, mode, W - w, dp_order, dptr, didx, dcptr, dcidx, lptr, lidx, lmark)
            if code == 1:
                S[S_REASON] = X_DP_WIDTH
                return R_REJECT, rec
            if code == 2:
                S[S_REASON] = X_DP_WORK
                return R_REJECT, rec
            if mu <= W - w:
                S[S_REASON] = X_DP_BOUND
                return R_REJECT, rec
        elif op == OP_SPLIT_CLASS:
            # layout 5: children j = 1..r share (In, Out); child j has class context j
            if ncls == 0:
                S[S_REASON] = X_CLASS_ABSENT
                return R_REJECT, rec
            if S[S_CLS] != 0:
                S[S_REASON] = X_CLASS_CONTEXT
                return R_REJECT, rec
            d = S[S_DEPTH]
            f_type[d] = FR_CLASS
            f_off[d] = S[S_POOL]
            f_k[d] = ncls
            f_i[d] = -1
            S[S_DEPTH] = d + 1
        elif op == OP_CLOSE_PROJ:
            pr, p, st = _varint(buf, p, end)
            if st == 1:
                return R_NEED_DATA, rec
            if st != 0:
                S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                return R_REJECT, rec
            if pr >= pt_cls.shape[0]:
                S[S_REASON] = X_PROJ_RANGE
                return R_REJECT, rec
            if S[S_CLS] == 0 or S[S_CLS] != pt_cls[pr]:
                S[S_REASON] = X_PROJ_CONTEXT
                return R_REJECT, rec
            if pt_D[pr] <= W:
                S[S_REASON] = X_PROJ_BOUND
                return R_REJECT, rec
        elif op == OP_SPLIT_CYCLE:
            lmax, p, st = _varint(buf, p, end)
            if st == 1:
                return R_NEED_DATA, rec
            if st != 0:
                S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                return R_REJECT, rec
            t, p, st = _varint(buf, p, end)
            if st == 1:
                return R_NEED_DATA, rec
            if st != 0:
                S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                return R_REJECT, rec
            if t > MAX_SYMS:
                S[S_REASON] = X_SYM_COUNT
                return R_REJECT, rec
            for j in range(t):
                g, p, st = _varint(buf, p, end)
                if st == 1:
                    return R_NEED_DATA, rec
                if st != 0:
                    S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                    return R_REJECT, rec
                scratch[j] = g
            if w != 0:
                S[S_REASON] = X_CYCLE_IN
                return R_REJECT, rec
            if lmax < 3 or lmax > MAX_CYCLE_LEN:
                S[S_REASON] = X_CYCLE_LEN
                return R_REJECT, rec
            for j in range(t):
                if scratch[j] >= T:
                    S[S_REASON] = X_SYM_RANGE
                    return R_REJECT, rec
            for j in range(t):
                g = scratch[j]
                if sym_rowperm[g] == 0 or (S[S_CLS] != 0 and sym_classpres[g] == 0):
                    S[S_REASON] = X_CYCLE_SYM
                    return R_REJECT, rec
                for q in range(n):
                    if qstate[q] == 2 and qstate[syms[g, q]] != 2:
                        S[S_REASON] = X_SYM_MOVES
                        return R_REJECT, rec
            delta = -1
            for q in range(n):
                if qstate[q] == 0 and (delta < 0 or colw[q] < delta):
                    delta = colw[q]
            if delta < 3:
                S[S_REASON] = X_CYCLE_DEGREE
                return R_REJECT, rec
            if W >= _moore(delta, lmax + 1):
                S[S_REASON] = X_CYCLE_MOORE
                return R_REJECT, rec
            if S[S_CYCREADY] == 0 or S[S_CYCREC] != rec:
                S[S_CYCL] = lmax  # the driver enumerates the children (generators in scratch[:t])
                S[S_CYCT] = t
                return R_NEED_CYCLE, rec
            S[S_CYCREADY] = 0
            K = cyc_ptr.shape[0] - 1
            tot = cyc_ptr[K]
            top = S[S_POOL]
            need = top + 5 + K + tot
            if need > pool.shape[0]:
                S[S_CYCREADY] = 1  # the children stay valid while the pool grows
                S[S_POOLNEED] = need
                return R_NEED_POOL, rec
            pool[top] = K
            pool[top + 1] = S[S_GIRTH]
            pool[top + 2] = S[S_NONCANON]
            pool[top + 3] = 1 if (S[S_NONCANON] != 0 or t > 0) else 0
            for i in range(K + 1):
                pool[top + 4 + i] = cyc_ptr[i]
            base = top + 5 + K
            for i in range(tot):
                pool[base + i] = cyc_idx[i]
            d = S[S_DEPTH]
            f_type[d] = FR_CYCLE
            f_off[d] = top
            f_k[d] = K
            f_i[d] = -1
            S[S_DEPTH] = d + 1
            S[S_POOL] = base + tot
        elif op == OP_CLOSE_CYCLE:
            ell, p, st = _varint(buf, p, end)
            if st == 1:
                return R_NEED_DATA, rec
            if st != 0:
                S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                return R_REJECT, rec
            if ell < 2 or ell > MAX_CYCLE_LEN:
                S[S_REASON] = X_CYCLE_WALK
                return R_REJECT, rec
            for j in range(ell):
                v, p, st = _varint(buf, p, end)
                if st == 1:
                    return R_NEED_DATA, rec
                if st != 0:
                    S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                    return R_REJECT, rec
                scratch[j] = v
            for j in range(ell):
                v, p, st = _varint(buf, p, end)
                if st == 1:
                    return R_NEED_DATA, rec
                if st != 0:
                    S[S_REASON] = X_VARINT_LONG if st == 2 else X_VARINT_RANGE
                    return R_REJECT, rec
                scratch2[j] = v
            if S[S_GIRTH] == 0 or ell >= S[S_GIRTH]:
                S[S_REASON] = X_CYCLE_CONTEXT
                return R_REJECT, rec
            S[S_STAMP] += 1
            stamp = S[S_STAMP]
            for j in range(ell):
                q = scratch[j]
                c = scratch2[j]
                if q >= n or qstate[q] != 1 or qmark[q] == stamp or c >= m:
                    S[S_REASON] = X_CYCLE_WALK
                    return R_REJECT, rec
                qmark[q] = stamp
            for j in range(ell):
                c = scratch2[j]
                if c == scratch2[(j + ell - 1) % ell]:
                    S[S_REASON] = X_CYCLE_WALK
                    return R_REJECT, rec
                for q in (scratch[j], scratch[(j + 1) % ell]):
                    inrow = False
                    for u in range(cptr[q], cptr[q + 1]):
                        if cidx[u] == c:
                            inrow = True
                    if not inrow:
                        S[S_REASON] = X_CYCLE_WALK
                        return R_REJECT, rec
        else:
            S[S_REASON] = X_UNEXPECTED_OP
            return R_REJECT, rec
        pos = p
        e = _ascend(qstate, cptr, cidx, m, sigma, beta, Bcols, f_type, f_off, f_k, f_i, pool, wit, S, fpcol, fpv)
        if e == E_FAILED:
            S[S_EV] = EV_FAILED
            return R_EVENT, pos


def _enumerate_children(n, lmax, cptr, cidx, rptr, ridx, order, rank_of, qstate, syms, gens):
    """Layout 5, SPLIT_CYCLE: (reason or '', child offsets, child qubits), children in the order of
    docs/certificates.md: orbit of the representative, then size, then the sorted priority ranks; each child's
    qubits in priority order."""
    cap = 1 << 16
    while True:
        rec = np.zeros((cap, lmax + 2), dtype=np.int64)
        nrec, st = _cycle_records(
            n, lmax, cptr, cidx, rptr, ridx, order, rank_of, qstate, syms, gens, rec, MAX_CYCLE_WORK
        )
        if st == 3 and cap < 16 * MAX_CYCLE_CHILDREN:
            cap *= 4
            continue
        break
    if st == 3:
        return "cycle_count", None, None
    if st == 2:
        return "cycle_work", None, None
    u = np.unique(rec[:nrec], axis=0) if nrec else np.zeros((0, lmax + 2), dtype=np.int64)
    if len(u) > MAX_CYCLE_CHILDREN:
        return "cycle_count", None, None
    sizes = u[:, 1]
    ptr = np.zeros(len(u) + 1, dtype=np.int64)
    np.cumsum(sizes, out=ptr[1:])
    idx = np.zeros(max(int(ptr[-1]), 1), dtype=np.int64)
    for i in range(len(u)):
        idx[ptr[i] : ptr[i + 1]] = order[u[i, 2 : 2 + sizes[i]]]
    return "", ptr, idx


def cycle_children(H, order, out, syms, gens, lmax):
    """Layout 5, SPLIT_CYCLE, for provers: the children of SPLIT_CYCLE lmax gens at a node with In = {} and the
    given Out, exactly as the checker enumerates them (same code), as a list of qubit lists in the order the
    subtrees must follow.  H: the sector's check matrix (H = Hz for sector X) with its rows as given;
    order: the header's ORDER (priority order of the qubits); out: the qubits of Out; syms: the header's symmetries
    (image lists); gens: indices into syms.  The record's preconditions (degrees, Moore bound, row-permuting
    generators that map Out to itself) are not checked here."""
    H = np.asarray(H, dtype=np.uint8)
    m, n = H.shape
    order = np.asarray(order, dtype=np.int64)
    rank_of = np.empty(n, dtype=np.int64)
    rank_of[order] = np.arange(n, dtype=np.int64)
    rows = [sorted(np.flatnonzero(H[c]).tolist(), key=lambda q: rank_of[q]) for c in range(m)]
    rptr = np.zeros(m + 1, dtype=np.int64)
    for c, row in enumerate(rows):
        rptr[c + 1] = rptr[c] + len(row)
    ridx = np.array([q for row in rows for q in row] + [0], dtype=np.int64)
    cols = [[] for _ in range(n)]
    for c, row in enumerate(rows):
        for q in row:
            cols[q].append(c)
    cptr = np.zeros(n + 1, dtype=np.int64)
    for q in range(n):
        cptr[q + 1] = cptr[q] + len(cols[q])
    cidx = np.array([c for col in cols for c in col] + [0], dtype=np.int64)
    qstate = np.zeros(n, dtype=np.int8)
    qstate[list(out)] = 2
    S = np.array(syms, dtype=np.int64).reshape(len(syms), n) if len(syms) else np.zeros((1, n), dtype=np.int64)
    err, ptr, idx = _enumerate_children(
        n, lmax, cptr, cidx, rptr, ridx, order, rank_of, qstate, S, np.array(gens, dtype=np.int64)
    )
    if err:
        raise ValueError(err)
    return [idx[ptr[i] : ptr[i + 1]].tolist() for i in range(len(ptr) - 1)]


def _pack_cols(B: np.ndarray, n: int) -> np.ndarray:
    nb = max(1, (B.shape[0] + 63) // 64)
    out = np.zeros((n, nb), dtype=np.uint64)
    for i in range(B.shape[0]):
        for q in np.flatnonzero(B[i]):
            out[q, i >> 6] |= np.uint64(1) << np.uint64(i & 63)
    return out


def _pack_rows(H: np.ndarray) -> np.ndarray:
    m, n = H.shape
    nw = max(1, (n + 63) // 64)
    out = np.zeros((m, nw), dtype=np.uint64)
    for r in range(m):
        for q in np.flatnonzero(H[r]):
            out[r, q >> 6] |= np.uint64(1) << np.uint64(q & 63)
    return out


class _HeaderError(Exception):
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class FastChecker:
    """Feed the certificate with feed(chunk) (any chunking) and call finish() at the end of the stream."""

    def __init__(self, Hx, Hz, sector: str):
        Hx, Hz = gf2.as_gf2(Hx), gf2.as_gf2(Hz)
        if sector not in ("X", "Z"):
            raise ValueError(f"unknown sector {sector!r}")
        H, G = (Hz, Hx) if sector == "X" else (Hx, Hz)
        # Hx Hz^T = 0 row by row (a dense int64 product takes tens of seconds at n = 3000)
        if any((Hz[:, np.flatnonzero(row)].sum(axis=1, dtype=np.int64) & 1).any() for row in Hx):
            raise ValueError("H G^T != 0: not a CSS code")
        self.H = np.ascontiguousarray(H)
        self.n, self.m = H.shape[1], H.shape[0]
        self._H_int = gf2.pack_rows(H)
        self._G_int = gf2.pack_rows(G)
        self._H_basis = gf2.Basis(self._H_int)
        self._G_basis = gf2.Basis(self._G_int)
        self.even = self._H_basis.contains((1 << self.n) - 1)
        # k = 1, every row of G even and ker H not all even: every nontrivial logical is odd (docs/certificates.md, section 1)
        self.odd = (
            self.n - self._H_basis.rank - self._G_basis.rank == 1
            and not self.even
            and not (G.sum(axis=1, dtype=np.int64) & 1).any()
        )
        self._kerG = gf2.kernel_basis(G)
        self.Bcols = _pack_cols(self._kerG, self.n)
        self.Hpk = _pack_rows(H)
        # rows of G (CLOSE_STAB)
        g_rows = [np.flatnonzero(G[j]) for j in range(G.shape[0])]
        self.gptr = np.zeros(len(g_rows) + 1, dtype=np.int64)
        for j, row in enumerate(g_rows):
            self.gptr[j + 1] = self.gptr[j] + len(row)
        self.gidx = np.concatenate(g_rows + [np.zeros(0, dtype=np.int64)]).astype(np.int64)
        # linear fingerprints of the columns of H (CLOSE_TAIL): fp(H C) = XOR of fp(column) over C
        rowfp = np.zeros(self.m, dtype=np.uint64)
        mask64, x = (1 << 64) - 1, 0
        for r in range(self.m):  # splitmix64, fixed seed: deterministic
            x = (x + 0x9E3779B97F4A7C15) & mask64
            z = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & mask64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
            rowfp[r] = z ^ (z >> 31)
        self.fpcol = np.zeros(self.n, dtype=np.uint64)
        for r in range(self.m):
            for q in np.flatnonzero(H[r]):
                self.fpcol[q] ^= rowfp[r]
        self.fp_q = np.argsort(self.fpcol, kind="stable").astype(np.int64)
        self.fp_sorted = self.fpcol[self.fp_q].copy()
        self.fpv = np.zeros(1, dtype=np.uint64)
        self.report = CheckReport(status="ok", n=self.n, even=self.even, odd=self.odd)
        self._data = bytearray()
        self._base = 0  # stream offset of self._data[0]
        self._ready = False  # header parsed
        self._dead = False  # rejected
        self._region_ok = {}  # layout 4: verified regions, kept across the certificates of a stream
        self._level = None
        self.colw = np.asarray(H.sum(axis=0, dtype=np.int64), dtype=np.int64)  # layout 5: SPLIT_CYCLE degrees
        self._v5_ok = {}  # layout 5: verified class rows / projections, kept across the certificates
        self._cyc_cache = {}  # layout 5: SPLIT_CYCLE children of the current header

    # ---- header ---------------------------------------------------------------------------------------------
    @staticmethod
    def _rd(buf: bytes, p: int):
        v = 0
        for i in range(MAX_VARINT_BYTES):
            if p >= len(buf):
                raise _HeaderError("header_short")
            b = buf[p]
            p += 1
            v |= (b & 0x7F) << (7 * i)
            if b < 0x80:
                if v >= VARINT_LIMIT:
                    raise _HeaderError("varint_range")
                return v, p
        raise _HeaderError("varint_long")

    def _perm(self, buf, p):
        img = []
        for _ in range(self.n):
            v, p = self._rd(buf, p)
            img.append(v)
        if sorted(img) != list(range(self.n)):
            raise _HeaderError("not_a_permutation")
        return img, p

    def _vectors(self, hb, p, limit, reason):
        count, p = self._rd(hb, p)
        if count > limit:
            raise _HeaderError(reason)
        out, total = [], 0
        for _ in range(count):
            k, p = self._rd(hb, p)
            total += k
            if k < 1 or k > self.n or total > MAX_DP_ENTRIES:
                raise _HeaderError(reason)
            idx = []
            for _ in range(k):
                v, p = self._rd(hb, p)
                idx.append(v)
            row = np.array(idx, dtype=np.int64)
            if len(np.unique(row)) != k or row.max() >= self.n:
                raise _HeaderError(reason)
            out.append(np.sort(row))
        return out, p

    def _parse_dp(self, hb, p):
        """Layout 2: the DP section, or None."""
        flag, p = self._rd(hb, p)
        if flag == 0:
            return None, p
        if flag != 1:
            raise _HeaderError("dp_flag")
        order, p = self._perm(hb, p)
        rows, p = self._vectors(hb, p, DP_ROWS_FACTOR * self.m, "dp_rows")
        for row in rows:
            if not self._H_basis.contains(gf2.pack_support(row.tolist())):
                raise _HeaderError("dp_row")
        logicals, p = self._vectors(hb, p, self.n, "dp_logicals")
        if logicals:
            span = gf2.Basis(self._H_int + [gf2.pack_support(v.tolist()) for v in logicals])
            if not all(span.contains(v) for v in gf2.pack_rows(self._kerG)):
                raise _HeaderError("dp_logicals")
        return (order, rows, logicals), p

    @staticmethod
    def _csr(arrays):
        ptr = np.zeros(len(arrays) + 1, dtype=np.int64)
        if arrays:
            np.cumsum([len(a) for a in arrays], out=ptr[1:])
        idx = np.concatenate(list(arrays) + [np.zeros(1, dtype=np.int64)]).astype(np.int64)
        return ptr, idx

    def _setup_dp(self, dp) -> None:
        n = self.n
        self.lmark = np.zeros(n, dtype=np.uint8)
        if dp is None:
            self.dp_on = 0
            self.dp_order = np.arange(n, dtype=np.int64)
            self.dptr, self.didx = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
            self.dcptr, self.dcidx = np.zeros(n + 1, dtype=np.int64), np.zeros(1, dtype=np.int64)
            self.lptr, self.lidx = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
            return
        order, rows, logicals = dp
        self.dp_on = 1
        self.dp_order = np.array(order, dtype=np.int64)
        if rows:
            self.dptr, self.didx = self._csr(rows)
            rid = np.repeat(np.arange(len(rows), dtype=np.int64), np.diff(self.dptr))
            qs = self.didx[:-1]
            by_col = np.argsort(qs, kind="stable")  # column -> DP rows, rows in increasing order
            self.dcptr = np.zeros(n + 1, dtype=np.int64)
            np.cumsum(np.bincount(qs, minlength=n), out=self.dcptr[1:])
            self.dcidx = np.concatenate([rid[by_col], np.zeros(1, dtype=np.int64)])
        else:  # the original rows of H
            self.dptr = self.rptr[: self.m + 1].copy()
            self.didx = self.ridx[: int(self.rptr[self.m])].copy()
            self.dcptr, self.dcidx = self.cptr.copy(), self.cidx.copy()
        self.lptr, self.lidx = self._csr(logicals)

    def _parse_regions(self, hb: bytes, p: int):
        """Layout 4: R regions, each a set U of qubits on whose complement no nontrivial logical is supported,
        verified by |F| - rank(H_F) = rank(G) - rank(G_U) with F the complement of U.  Every nontrivial logical
        then meets U, so a region that In does not meet acts as an odd check."""
        R, p = self._rd(hb, p)
        if R > MAX_REGIONS:
            raise _HeaderError("region_count")
        n, total, out = self.n, 0, []
        for _ in range(R):
            k, p = self._rd(hb, p)
            total += k
            if k < 1 or k > n or total > MAX_REGION_ENTRIES:
                raise _HeaderError("region")
            idx = []
            for _ in range(k):
                v, p = self._rd(hb, p)
                idx.append(v)
            if len(set(idx)) != k or any(q >= n for q in idx):
                raise _HeaderError("region")
            key = frozenset(idx)
            if key not in self._region_ok:
                self._region_ok[key] = self._correctable_complement(idx)
            if not self._region_ok[key]:
                raise _HeaderError("region_not_correctable")
            out.append(sorted(idx))
        return out, p

    def _read_set(self, hb, p, limit, reason):
        """k (1 <= k <= limit), then k distinct integers below limit."""
        k, p = self._rd(hb, p)
        if k < 1 or k > limit:
            raise _HeaderError(reason)
        idx = []
        for _ in range(k):
            v, p = self._rd(hb, p)
            idx.append(v)
        if len(set(idx)) != k or max(idx) >= limit:
            raise _HeaderError(reason)
        return idx, p

    def _parse_v5(self, hb: bytes, p: int):
        """Layout 5: logical class rows, class terms, projections and projection terms (docs/certificates.md)."""
        n = self.n
        r, p = self._rd(hb, p)
        if r > n:
            raise _HeaderError("class_rows")
        rows, total = [], 0
        for _ in range(r):
            idx, p = self._read_set(hb, p, n, "class_rows")
            total += len(idx)
            if total > MAX_CLASS_ENTRIES:
                raise _HeaderError("class_rows")
            rows.append(idx)
        row_int = [gf2.pack_support(x) for x in rows]
        if r:
            key = ("rows", tuple(tuple(sorted(x)) for x in rows))
            if key not in self._v5_ok:
                span = gf2.Basis(self._H_int + row_int)
                self._v5_ok[key] = all(span.contains(v) for v in gf2.pack_rows(self._kerG))
            if not self._v5_ok[key]:
                raise _HeaderError("class_rows_span")
        s, p = self._rd(hb, p)
        terms, term_cls, total = [], [], 0
        for _ in range(s):
            c, p = self._rd(hb, p)
            if c < 1 or c > r:
                raise _HeaderError("class_term")
            idx, p = self._read_set(hb, p, n, "class_term")
            total += len(idx)
            if total > MAX_CLASS_ENTRIES:
                raise _HeaderError("class_term")
            if not self._H_basis.contains(gf2.pack_support(idx) ^ row_int[c - 1]):
                raise _HeaderError("class_term_class")
            terms.append(sorted(idx))
            term_cls.append(c)
        P, p = self._rd(hb, p)
        projs, total_g, total_h = [], 0, 0
        for _ in range(P):
            npr, p = self._rd(hb, p)
            if npr < 1 or npr > n:
                raise _HeaderError("projection")
            masks, seen = [], set()
            for _ in range(npr):
                idx, p = self._read_set(hb, p, n, "projection")
                total_g += len(idx)
                if total_g > MAX_PROJ_ENTRIES or seen.intersection(idx):
                    raise _HeaderError("projection_groups")
                seen.update(idx)
                masks.append(gf2.pack_support(idx))
            h, p = self._rd(hb, p)
            if h > MAX_PROJ_ENTRIES:
                raise _HeaderError("projection")
            sub = []
            for _ in range(h):
                idx, p = self._read_set(hb, p, npr, "projection_rows")
                total_h += len(idx)
                if total_h > MAX_PROJ_ENTRIES:
                    raise _HeaderError("projection_rows")
                lift = 0
                for t in idx:
                    lift ^= masks[t]
                if not self._H_basis.contains(lift):
                    raise _HeaderError("projection_lift")
                sub.append(idx)
            projs.append({"n": npr, "masks": masks, "rows": sub, "kernel": None})
        s2, p = self._rd(hb, p)
        if s2 > MAX_PROJ_TERMS:
            raise _HeaderError("projection_terms")
        pt_cls, pt_D = [], []
        for _ in range(s2):
            pid, p = self._rd(hb, p)
            c, p = self._rd(hb, p)
            D, p = self._rd(hb, p)
            if pid >= P or c < 1 or c > r or D < 1:
                raise _HeaderError("projection_term")
            pr = projs[pid]
            y, p = self._read_set(hb, p, pr["n"], "projection_term")
            lift = 0
            for t in y:
                lift ^= pr["masks"][t]
            if not self._H_basis.contains(lift ^ row_int[c - 1]):
                raise _HeaderError("projection_term_class")
            if D > self._proj_min_weight(pr, y):
                raise _HeaderError("projection_term_bound")
            pt_cls.append(c)
            pt_D.append(D)
        if r == 0 and (s or P or s2):
            raise _HeaderError("class_absent")
        return {
            "rows": rows,
            "row_int": row_int,
            "terms": terms,
            "term_cls": term_cls,
            "pt_cls": pt_cls,
            "pt_D": pt_D,
        }, p

    def _proj_min_weight(self, pr, y) -> int:
        """min |u| over u in ker H' with <y, u> = 1 (INF_D when there is none), by enumerating ker H'."""
        if pr["kernel"] is None:
            npr = pr["n"]
            Hp = np.zeros((max(len(pr["rows"]), 1), npr), dtype=np.uint8)
            for i, row in enumerate(pr["rows"]):
                Hp[i, row] = 1
            K = gf2.kernel_basis(Hp)
            if len(K) > MAX_PROJ_DIM:
                raise _HeaderError("projection_dim")
            pr["kernel"] = [gf2.pack_support(np.flatnonzero(k).tolist()) for k in K]
        K = pr["kernel"]
        ymask = gf2.pack_support(list(y))
        best = INF_D
        u = 0
        for i in range(1, 1 << len(K)):  # Gray code
            u ^= K[(i & -i).bit_length() - 1]
            if bin(u & ymask).count("1") & 1:
                w = bin(u).count("1")
                if w < best:
                    best = w
        return best

    def _setup_v5(self, v5, syms) -> None:
        T = len(syms)
        self._cyc_cache = {}
        self.cyc_ptr = np.zeros(1, dtype=np.int64)
        self.cyc_idx = np.zeros(1, dtype=np.int64)
        if v5 is None:
            self.ncls = 0
            self.ct_cls = np.zeros(0, dtype=np.int64)
            self.pt_cls = np.zeros(0, dtype=np.int64)
            self.pt_D = np.zeros(0, dtype=np.int64)
            self.sym_rowperm = np.zeros(T, dtype=np.int8)
            self.sym_classpres = np.zeros(T, dtype=np.int8)
            return
        self.ncls = len(v5["rows"])
        self.ct_cls = np.array(v5["term_cls"], dtype=np.int64)
        self.pt_cls = np.array(v5["pt_cls"], dtype=np.int64)
        self.pt_D = np.array(v5["pt_D"], dtype=np.int64)
        # symmetries: does pi permute the original rows of H (as a multiset of supports)?  does it keep every
        # class row in its class (pi(l_i) + l_i in rowspace(H))?
        from collections import Counter

        hrows = [tuple(np.flatnonzero(self.H[c]).tolist()) for c in range(self.m)]
        base = Counter(hrows)
        self.sym_rowperm = np.zeros(T, dtype=np.int8)
        self.sym_classpres = np.zeros(T, dtype=np.int8)
        for g, img in enumerate(syms):
            imgs = Counter(tuple(sorted(img[q] for q in row)) for row in hrows)
            self.sym_rowperm[g] = 1 if imgs == base else 0
            ok = True
            for row, vint in zip(v5["rows"], v5["row_int"]):
                if not self._H_basis.contains(gf2.pack_support([img[q] for q in row]) ^ vint):
                    ok = False
                    break
            self.sym_classpres[g] = 1 if ok else 0

    def _cycle_children(self, lmax: int, gens) -> str:
        """Layout 5, SPLIT_CYCLE: the children into cyc_ptr / cyc_idx (cached per header); '' or the reason for a
        rejection."""
        key = (lmax, tuple(gens), (self.qstate == 2).tobytes())
        hit = self._cyc_cache.get(key)
        if hit is None:
            err, ptr, idx = _enumerate_children(
                self.n,
                lmax,
                self.cptr,
                self.cidx,
                self.rptr,
                self.ridx,
                self.order,
                self.rank_of,
                self.qstate,
                self.syms,
                np.array(gens, dtype=np.int64),
            )
            if err:
                return err
            hit = (ptr, idx)
            self._cyc_cache[key] = hit
        self.cyc_ptr, self.cyc_idx = hit
        return ""

    def _correctable_complement(self, U) -> bool:
        """Whether no nontrivial logical is supported on the complement F of U."""
        mask_u = 0
        for q in U:
            mask_u |= 1 << q
        mask_f = ((1 << self.n) - 1) ^ mask_u
        hf = gf2.Basis(r & mask_f for r in self._H_int)
        gu = gf2.Basis(r & mask_u for r in self._G_int)
        return (self.n - len(U)) - hf.rank == self._G_basis.rank - gu.rank

    def _parse_header(self, hb: bytes) -> None:
        n = self.n
        p = 0
        hn, p = self._rd(hb, p)
        hm, p = self._rd(hb, p)
        if hn != n or hm != self.m:
            raise _HeaderError("instance_size")
        flag, p = self._rd(hb, p)
        if flag == 0:
            order = list(range(n))
        elif flag == 1:
            order, p = self._perm(hb, p)
        else:
            raise _HeaderError("order_flag")
        rank = [0] * n
        for i, q in enumerate(order):
            rank[q] = i
        checks = [np.flatnonzero(self.H[c]).tolist() for c in range(self.m)]
        e, p = self._rd(hb, p)
        if e > EXTRA_COUNT_FACTOR * self.m:
            raise _HeaderError("extra_check")
        listed = 0
        for _ in range(e):
            k, p = self._rd(hb, p)
            listed += k
            if k < 1 or k > self.m or listed > EXTRA_TOTAL_FACTOR * self.m:
                raise _HeaderError("extra_check")
            idx = []
            for _ in range(k):
                v, p = self._rd(hb, p)
                idx.append(v)
            if k < 1 or len(set(idx)) != k or any(i >= self.m for i in idx):
                raise _HeaderError("extra_check")
            support = set()
            for i in idx:
                support.symmetric_difference_update(checks[i])
            checks.append(sorted(support))
        T, p = self._rd(hb, p)
        if T > MAX_SYMS:
            raise _HeaderError("sym_count")
        syms = []
        for _ in range(T):
            img, p = self._perm(hb, p)
            for rows, basis in ((self._H_int, self._H_basis), (self._G_int, self._G_basis)):
                for row in rows:
                    im = 0
                    x = row
                    while x:
                        low = x & -x
                        im |= 1 << img[low.bit_length() - 1]
                        x ^= low
                    if not basis.contains(im):
                        raise _HeaderError("sym_not_automorphism")
            syms.append(img)
        dp = None
        if self.version >= 2:
            dp, p = self._parse_dp(hb, p)
        regions = []
        if self.version >= 4:
            regions, p = self._parse_regions(hb, p)
        v5 = None
        if self.version >= 5:
            v5, p = self._parse_v5(hb, p)
        if p != len(hb):
            raise _HeaderError("header_trailing")
        cterms = [] if v5 is None else v5["terms"]
        checks = checks + regions + cterms  # regions, then class terms, follow the checks
        m_tot = len(checks)
        rptr = np.zeros(m_tot + 1, dtype=np.int64)
        for c, row in enumerate(checks):
            rptr[c + 1] = rptr[c] + len(row)
        ridx = np.zeros(int(rptr[-1]), dtype=np.int64)
        cols = [[] for _ in range(n)]
        for c, row in enumerate(checks):
            srt = sorted(row, key=lambda q: rank[q])
            ridx[rptr[c] : rptr[c + 1]] = srt
            if c < self.m:  # per-node updates cover the original checks only
                for q in row:
                    cols[q].append(c)
        cptr = np.zeros(n + 1, dtype=np.int64)
        for q in range(n):
            cptr[q + 1] = cptr[q] + len(cols[q])
        cidx = np.array([c for col in cols for c in col], dtype=np.int64)
        self.rptr, self.ridx, self.cptr, self.cidx = rptr, ridx, cptr, cidx
        self.rank_of = np.array(rank, dtype=np.int64)
        self.order = np.array(order, dtype=np.int64)
        self.syms = np.array(syms, dtype=np.int64).reshape(T, n)
        nb = self.Bcols.shape[1]
        self.qstate = np.zeros(n, dtype=np.int8)
        self.sigma = np.zeros(self.m, dtype=np.uint8)
        self.beta = np.zeros(nb, dtype=np.uint64)
        self.f_type = np.zeros(n + 3, dtype=np.int8)
        self.f_off = np.zeros(n + 3, dtype=np.int64)
        self.f_k = np.zeros(n + 3, dtype=np.int64)
        self.f_i = np.zeros(n + 3, dtype=np.int64)
        self.pool = np.zeros(4 * n + 64, dtype=np.int64)
        self.qmark = np.zeros(n, dtype=np.int64)
        self.cmark = np.zeros(m_tot, dtype=np.int64)
        self.acc = np.zeros(max(n, m_tot) + 1, dtype=np.int64)
        self.scratch = np.zeros(max(n, m_tot, MAX_SYMS) + 1, dtype=np.int64)
        self.scratch2 = np.zeros(max(n, m_tot) + 1, dtype=np.int64)
        self.uf = np.zeros(n, dtype=np.int64)
        self.wit = np.zeros(n, dtype=np.int64)
        self.S = np.zeros(N_SCALARS, dtype=np.int64)
        self.S[S_MODE] = M_LEVEL
        self.S[S_NREG] = len(regions)
        self.S[S_NCT] = len(cterms)
        self._setup_v5(v5, syms)
        self.gmark = np.zeros(len(self.gptr), dtype=np.int64)
        self.tog = np.zeros(n, dtype=np.uint8)
        self.rtog = np.zeros(self.m + 1, dtype=np.uint8)
        self._setup_dp(dp)

    # ---- streaming ------------------------------------------------------------------------------------------
    def feed(self, chunk) -> None:
        """The stream is one or more certificates in a row: a new header may start wherever a level may (right
        after a header, END or ABORT), and the levels after it are checked under it."""
        if self._dead:
            return
        self._data += chunk
        while not self._dead:
            if not self._ready and not self._header():
                return
            if not self._run():
                return

    def _header(self) -> bool:
        """Parses the header at the start of the buffer; False if it is incomplete or rejected."""
        if len(self._data) >= 4 and bytes(self._data[:4]) != MAGIC:
            self._reject("magic", self._base)
            return False
        if len(self._data) >= 5 and self._data[4] not in VERSIONS:
            self._reject("version", self._base + 4)
            return False
        if len(self._data) < 9:
            return False
        (hlen,) = struct.unpack("<I", bytes(self._data[5:9]))
        if hlen > MAX_HEADER_BYTES:
            self._reject("header_size", self._base + 5)
            return False
        if len(self._data) < 9 + hlen:
            return False
        self.version = self._data[4]
        try:
            self._parse_header(bytes(self._data[9 : 9 + hlen]))
        except _HeaderError as e:
            self._reject(e.reason, self._base + 9)
            return False
        del self._data[: 9 + hlen]
        self._base += 9 + hlen
        self._ready = True
        return True

    def _reject(self, reason: str, offset: int) -> None:
        self._dead = True
        self.report.status, self.report.reason, self.report.offset = "rejected", reason, offset

    def step(self, buf, pos, end):
        """One call of the state machine on buf[pos:end] with this checker's state (also used by the tests)."""
        return _step(
            buf,
            pos,
            end,
            self.n,
            self.m,
            self.rptr,
            self.ridx,
            self.cptr,
            self.cidx,
            self.rank_of,
            self.order,
            self.syms,
            self.Bcols,
            self.Hpk,
            self.qstate,
            self.sigma,
            self.beta,
            self.f_type,
            self.f_off,
            self.f_k,
            self.f_i,
            self.pool,
            self.qmark,
            self.cmark,
            self.acc,
            self.scratch,
            self.scratch2,
            self.uf,
            self.wit,
            self.S,
            self.gptr,
            self.gidx,
            self.gmark,
            self.tog,
            self.rtog,
            self.fpcol,
            self.fpv,
            self.fp_sorted,
            self.fp_q,
            self.dp_on,
            self.dp_order,
            self.dptr,
            self.didx,
            self.dcptr,
            self.dcidx,
            self.lptr,
            self.lidx,
            self.lmark,
            int(self.version),
            self.ct_cls,
            self.pt_cls,
            self.pt_D,
            self.colw,
            self.sym_rowperm,
            self.sym_classpres,
            self.cyc_ptr,
            self.cyc_idx,
            int(self.ncls),
        )

    def _run(self) -> bool:
        """Checks the buffered records; True when a new header starts (between levels), False when more data is
        needed or the certificate is rejected."""
        buf = np.frombuffer(bytes(self._data), dtype=np.uint8)
        pos = 0
        end = len(buf)
        header = False
        while True:
            if int(self.S[S_MODE]) == M_LEVEL and pos < end and buf[pos] == MAGIC[0]:
                self._ready, header = False, True  # MAGIC[0] is no opcode
                break
            code, pos = self.step(buf, pos, end)
            if code == R_NEED_DATA:
                break
            if code == R_NEED_POOL:
                grown = np.zeros(max(2 * len(self.pool), int(self.S[S_POOLNEED]) + 64), dtype=np.int64)
                grown[: len(self.pool)] = self.pool
                self.pool = grown
                continue
            if code == R_NEED_CYCLE:
                err = self._cycle_children(int(self.S[S_CYCL]), [int(x) for x in self.scratch[: int(self.S[S_CYCT])]])
                if err:
                    self._reject(err, self._base + pos)
                    if self._level is not None and self._level.outcome == "incomplete":
                        self._level.nodes = int(self.S[S_NODES])
                    break
                self.S[S_CYCREADY] = 1
                self.S[S_CYCREC] = pos
                continue
            if code == R_REJECT:
                self._reject(REASONS[int(self.S[S_REASON])], self._base + pos)
                if self._level is not None and self._level.outcome == "incomplete":
                    self._level.nodes = int(self.S[S_NODES])
                break
            ev = int(self.S[S_EV])
            off = self._base + pos
            if ev == EV_START:
                self._level = LevelResult(int(self.S[S_EVW]), "incomplete")
                self.report.levels.append(self._level)
                if int(self.S[S_MODE]) == M_ABORT:  # the root itself is a counterexample (cannot happen)
                    self._failed(off)
            elif ev == EV_PROVED:
                self._level.outcome, self._level.end_offset = "proved", off
            elif ev == EV_ABORTED:
                self._level.outcome, self._level.end_offset = "aborted", off
            elif ev == EV_FAILED:
                self._failed(off)
            elif ev == EV_FAILED_END:
                self._level.end_offset = off
            self._level.nodes = int(self.S[S_NODES])
        del self._data[:pos]
        self._base += pos
        return header and not self._dead

    def _failed(self, offset: int) -> None:
        self._level.outcome, self._level.found_offset = "failed", offset
        self._level.witness = [int(q) for q in self.wit[: int(self.S[S_WITLEN])]]

    def finish(self) -> CheckReport:
        if self._level is not None and self._level.outcome == "incomplete":
            self._level.nodes = int(self.S[S_NODES])
        return self.report

    def check(self, data: bytes) -> CheckReport:
        self.feed(data)
        return self.finish()
