"""Trusted witness verifier: format, kernel condition, non-stabilizer, recomputed weight."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import gf2


@dataclass(frozen=True)
class VerifyResult:
    valid: bool
    weight: int | None
    reason: str  # ok | format | range | duplicate | empty | not_in_kernel | stabilizer


class SectorVerifier:
    """X: Hz x = 0 and x not in rowspace(Hx).  Z: Hx z = 0 and z not in rowspace(Hz)."""

    def __init__(self, Hx, Hz, sector: str):
        if sector not in ("X", "Z"):
            raise ValueError(f"unknown sector {sector!r}")
        Hx, Hz = gf2.as_gf2(Hx), gf2.as_gf2(Hz)
        self.sector = sector
        self.n = Hx.shape[1]
        checks, stabs = (Hz, Hx) if sector == "X" else (Hx, Hz)
        self._checks = np.ascontiguousarray(checks)
        self._stabs = gf2.Basis(gf2.pack_rows(stabs))

    def verify(self, support) -> VerifyResult:
        if not isinstance(support, (list, tuple)):
            return VerifyResult(False, None, "format")
        idx = []
        for q in support:
            # bool is a subclass of int; numpy integers are accepted, floats are not
            if isinstance(q, bool) or not isinstance(q, (int, np.integer)):
                return VerifyResult(False, None, "format")
            idx.append(int(q))
        if not idx:
            return VerifyResult(False, 0, "empty")
        if any(q < 0 or q >= self.n for q in idx):
            return VerifyResult(False, None, "range")
        if len(set(idx)) != len(idx):
            return VerifyResult(False, None, "duplicate")
        weight = len(idx)
        if (self._checks[:, idx].sum(axis=1, dtype=np.int64) % 2).any():
            return VerifyResult(False, weight, "not_in_kernel")
        if self._stabs.contains(gf2.pack_support(idx)):
            return VerifyResult(False, weight, "stabilizer")
        return VerifyResult(True, weight, "ok")


def duality_reason(img, x: SectorVerifier, z: SectorVerifier) -> str:
    """ "ok" if the qubit permutation q -> img[q] maps every row of Hz into rowspace(Hx) and every row of Hx into
    rowspace(Hz).  A permutation keeps dimensions, so it then maps rowspace(Hz) onto rowspace(Hx) and rowspace(Hx)
    onto rowspace(Hz), and with them the nontrivial X logicals onto the nontrivial Z logicals of the same weight:
    d_X = d_Z."""
    n = x.n
    if not isinstance(img, (list, tuple)) or len(img) != n:
        return "format"
    if any(isinstance(q, bool) or not isinstance(q, (int, np.integer)) for q in img):
        return "format"
    img = [int(q) for q in img]
    if sorted(img) != list(range(n)):
        return "not_a_permutation"
    for rows, basis in ((x._checks, x._stabs), (z._checks, z._stabs)):  # Hz into row(Hx), Hx into row(Hz)
        for row in rows:
            if not basis.contains(gf2.pack_support(img[q] for q in np.flatnonzero(row))):
                return "not_a_duality"
    return "ok"
