"""Proof search for one sector of codes without symmetries and without an X-Z duality.

It applies to codes of at most 512 qubits with fewer than 512 checks in each matrix, whose heaviest checks have
weight 15 or 16 and whose qubit degrees lie between 4 and 10 and differ by at least three (Proof.preview_pair). The
general search hands the levels from 9 on to engine.Tree.
"""

from ..structure import label_matrix
from .engine import Tree, translate
import numpy as np


def eligible(run):
    return (
        run.dual is None
        and not run.gens
        and not run.expanded
        and all(item.preview_pair and item.step == 1 for item in run.proofs)
        and all(rows.shape[1] <= 17 and len(rows) < 512 for rows, cols in run.adj)
    )


def make(check, stab):
    return Tree(check, label_matrix(stab))


def warmup(check, stab):
    list(make(check, stab).level(4))
    mapping = np.arange(2, dtype=np.int32)
    translate(np.array([16, 1], np.uint8), mapping, mapping, np.empty(16, np.uint8))
