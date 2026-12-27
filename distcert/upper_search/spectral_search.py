"""Lanczos approximation of the extreme eigenpairs of the normalized qubit adjacency D^-1/2 A D^-1/2.

A counts the rows that two qubits share and D holds its row sums. The trivial eigenvector D^1/2 1 is projected out
and the Lanczos basis is fully reorthogonalized. modes returns the eigenvalues in increasing order and the
approximate eigenvectors as rows; the upper-bound search sorts the qubits by these vectors to get column orders for
information sets.
"""

import numpy as np
from numba import njit


@njit(cache=True)
def lanczos(hi, hl, ci, cl, n, dim):
    dim = min(dim, n - 1)
    scale = np.zeros(n)
    for c in range(n):
        for z in range(cl[c]):
            scale[c] += hl[ci[c, z]] - 1
    constant = np.sqrt(scale)
    cn = np.sqrt(np.sum(constant * constant))
    if cn > 0:
        constant /= cn
    for c in range(n):
        scale[c] = 1 / np.sqrt(max(1.0, scale[c]))
    q = np.random.normal(0.0, 1.0, n)
    q -= np.sum(q * constant) * constant
    q /= max(1e-30, np.sqrt(np.sum(q * q)))
    basis = np.zeros((dim, n))
    alpha = np.zeros(dim)
    beta = np.zeros(max(0, dim - 1))
    y = np.zeros(len(hl))
    done = 0
    for j in range(dim):
        basis[j] = q
        for i in range(len(hl)):
            acc = 0.0
            for z in range(hl[i]):
                c = hi[i, z]
                acc += q[c] * scale[c]
            y[i] = acc
        zq = np.zeros(n)
        for c in range(n):
            acc = 0.0
            for t in range(cl[c]):
                acc += y[ci[c, t]]
            zq[c] = (acc - cl[c] * q[c] * scale[c]) * scale[c]
        alpha[j] = np.sum(q * zq)
        zq -= alpha[j] * q
        if j > 0:
            zq -= beta[j - 1] * basis[j - 1]
        zq -= np.sum(zq * constant) * constant
        for jj in range(j + 1):
            zq -= np.sum(zq * basis[jj]) * basis[jj]
        done = j + 1
        norm = np.sqrt(np.sum(zq * zq))
        if norm < 1e-12 or j + 1 == dim:
            break
        beta[j] = norm
        q = zq / norm
    return basis[:done], alpha[:done], beta[: max(0, done - 1)]


def modes(graph, n, dim=48):
    basis, a, b = lanczos(*graph, n, dim)
    tri = np.diag(a) + np.diag(b, 1) + np.diag(b, -1)
    vals, vecs = np.linalg.eigh(tri)
    return vals, vecs.T @ basis
