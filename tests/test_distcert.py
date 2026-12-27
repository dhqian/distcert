"""Tests of the three modes, the certificates and the command line on small codes with known distances.

The first run compiles the numba kernels of all three modes, which takes up to half an hour; numba caches them,
so later runs take a minute or two.
"""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from distcert import compute_distance, lower_bound, upper_bound, verify_certificates


def toric_code(L):
    """Check matrices of the L x L toric code (n = 2 L^2, k = 2, d = L)."""
    n = 2 * L * L
    h = lambda x, y: (x % L) * L + (y % L)  # noqa: E731
    v = lambda x, y: L * L + (x % L) * L + (y % L)  # noqa: E731
    Hx = np.zeros((L * L, n), dtype=np.uint8)
    Hz = np.zeros((L * L, n), dtype=np.uint8)
    for x in range(L):
        for y in range(L):
            for q in (h(x, y), h(x, y - 1), v(x, y), v(x - 1, y)):
                Hx[x * L + y, q] ^= 1
            for q in (h(x, y), h(x + 1, y), v(x, y), v(x, y + 1)):
                Hz[x * L + y, q] ^= 1
    return Hx, Hz


def steane_code():
    """The [[7, 1, 3]] Steane code."""
    H = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.uint8)
    return H.copy(), H.copy()


def hypergraph_product(a, b):
    """Hypergraph product of two classical check matrices: Hx = [A x I, I x B^T], Hz = [I x B, A^T x I]."""
    ma, na = a.shape
    mb, nb = b.shape
    Hx = np.hstack([np.kron(a, np.eye(nb, dtype=np.uint8)), np.kron(np.eye(ma, dtype=np.uint8), b.T)]) % 2
    Hz = np.hstack([np.kron(np.eye(na, dtype=np.uint8), b), np.kron(a.T, np.eye(mb, dtype=np.uint8))]) % 2
    return Hx.astype(np.uint8), Hz.astype(np.uint8)


def repetition(n):
    """Check matrix of the length-n repetition code (distance n)."""
    H = np.zeros((n - 1, n), dtype=np.uint8)
    for i in range(n - 1):
        H[i, i] = H[i, i + 1] = 1
    return H


CODES = {
    "steane": (steane_code(), 3),
    "toric4": (toric_code(4), 4),
    "toric5": (toric_code(5), 5),
    "hgp_rep3_rep5": (hypergraph_product(repetition(3), repetition(5)), 3),
}


def is_logical(Hx, Hz, sector, support):
    """`support` is a nontrivial logical operator of the given sector."""
    H, G = (Hz, Hx) if sector == "X" else (Hx, Hz)
    v = np.zeros(Hx.shape[1], dtype=np.uint8)
    v[list(support)] = 1
    if (H.astype(np.int64) @ v % 2).any():
        return False
    return gf2_rank(np.vstack([G, v])) > gf2_rank(G)


def gf2_rank(M):
    M = M.copy() % 2
    r = 0
    for c in range(M.shape[1]):
        rows = np.nonzero(M[r:, c])[0]
        if not len(rows):
            continue
        p = r + rows[0]
        M[[r, p]] = M[[p, r]]
        for q in np.nonzero(M[:, c])[0]:
            if q != r:
                M[q] ^= M[r]
        r += 1
        if r == M.shape[0]:
            break
    return r


@pytest.mark.parametrize("name", sorted(CODES))
def test_exact_mode(name):
    (Hx, Hz), d = CODES[name]
    r = compute_distance(Hx, Hz, time_limit=30)
    assert r.exact and r.lower == r.upper == d
    assert r.notes == []
    sector, support = r.logical
    assert len(support) == d and is_logical(Hx, Hz, sector, support)
    assert [t for t, _, _ in r.timeline] == sorted(t for t, _, _ in r.timeline)


@pytest.mark.parametrize("name", sorted(CODES))
def test_upper_mode(name):
    (Hx, Hz), d = CODES[name]
    u = upper_bound(Hx, Hz, time_limit=5)
    assert u.upper == d
    sector, support = u.logical
    assert is_logical(Hx, Hz, sector, support)
    for s in "XZ":
        us = upper_bound(Hx, Hz, time_limit=2, sector=s)
        assert us.upper is not None and us.upper >= d and us.logical[0] == s


@pytest.mark.parametrize("name", sorted(CODES))
def test_lower_mode(name):
    (Hx, Hz), d = CODES[name]
    r = lower_bound(Hx, Hz, time_limit=30)
    assert r.lower == d and r.notes == []
    r = lower_bound(Hx, Hz, time_limit=30, upper=d)
    assert r.lower == d
    for s in "XZ":
        assert lower_bound(Hx, Hz, time_limit=30, sector=s).lower >= d


def test_certificates_recheck_and_tamper(tmp_path):
    Hx, Hz = toric_code(4)
    r = compute_distance(Hx, Hz, time_limit=30, certificate_dir=tmp_path / "certs")
    assert r.exact and r.lower == 4
    assert verify_certificates(Hx, Hz, tmp_path / "certs", duality=r.duality) == 4
    # a corrupted stream is rejected and voids every lower bound
    bad = tmp_path / "bad"
    shutil.copytree(tmp_path / "certs", bad)
    for f in bad.glob("certificate_*.bin"):
        data = bytearray(f.read_bytes())
        if data:
            data[0] ^= 0xFF
            f.write_bytes(bytes(data))
    assert verify_certificates(Hx, Hz, bad, duality=r.duality) == 0
    # a certificate does not certify a different code
    Hx2, Hz2 = toric_code(5)
    assert verify_certificates(Hx2, Hz2, tmp_path / "certs") == 0


def test_without_verification():
    Hx, Hz = toric_code(4)
    r = compute_distance(Hx, Hz, time_limit=30, verify=False)
    assert r.lower == 0 and r.upper == 4 and not r.verified


def test_inputs():
    Hx, Hz = toric_code(4)
    sparse = pytest.importorskip("scipy.sparse")
    r = compute_distance(sparse.csr_matrix(Hx), Hz.tolist(), time_limit=30)
    assert r.exact and r.lower == 4
    with pytest.raises(ValueError):
        compute_distance(Hx, Hz[:, :-1])  # different numbers of qubits
    with pytest.raises(ValueError):
        compute_distance(Hx, Hx)  # Hx Hx^T != 0 for the toric code
    with pytest.raises(ValueError):
        compute_distance(Hx * 2, Hz)  # not a 0/1 matrix


def test_command_line(tmp_path):
    Hx, Hz = steane_code()
    path = tmp_path / "steane.npz"
    np.savez(path, Hx=Hx, Hz=Hz)
    for mode, keys in (("exact", {"lower", "upper", "exact"}), ("lower", {"lower"}), ("upper", {"upper"})):
        out = subprocess.run(
            [sys.executable, "-m", "distcert", str(path), "--mode", mode, "--time", "10", "--json"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        result = json.loads(out)
        assert keys <= set(result)
        for k in keys - {"exact"}:
            assert result[k] == 3
    version = subprocess.run(
        [sys.executable, "-m", "distcert", "--version"], capture_output=True, text=True, check=True
    ).stdout
    assert version.startswith("distcert ")


def test_example_runs():
    example = Path(__file__).resolve().parents[1] / "examples" / "quickstart.py"
    out = subprocess.run([sys.executable, str(example), "4"], capture_output=True, text=True, check=True).stdout
    assert "exact = True" in out
