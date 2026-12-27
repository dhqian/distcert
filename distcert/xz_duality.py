"""X<->Z dualities: qubit permutations that map rowspace(Hz) onto rowspace(Hx) and rowspace(Hx) onto rowspace(Hz).

Such a permutation maps the nontrivial X logicals onto the nontrivial Z logicals of the same weight, so d_X = d_Z.
find() looks for an isomorphism of the coloured Tanner graph onto the same graph with the X and Z checks swapped
(bliss, through python-igraph) and returns it only after checking it on the rows (the caller verifies it again)."""

import numpy as np


def tanner(H, G):
    """Tanner graph with the qubits (colour 0), the rows of H (colour 1) and the rows of G (colour 2) as vertices,
    and its vertex colours."""
    import igraph as ig

    n, m = H.shape[1], len(H)
    hrows, hcols = np.nonzero(H)
    grows, gcols = np.nonzero(G)
    edges = list(zip(hcols.tolist(), (hrows + n).tolist()))
    edges.extend(zip(gcols.tolist(), (grows + n + m).tolist()))
    return ig.Graph(n=n + m + len(G), edges=edges), [0] * n + [1] * m + [2] * len(G)


def find(Hx, Hz, raw=None):
    """A verified X<->Z duality as a list img (qubit q -> img[q]), or None.

    The permutation is returned only if it maps every row of Hz onto a row of Hx and every row of Hx onto a row of
    Hz. `raw` may pass the precomputed result of tanner(Hz, Hx)."""
    if Hx.shape[0] != Hz.shape[0]:
        return None  # an isomorphism maps the rows of Hz one to one onto the rows of Hx
    n, m = Hx.shape[1], Hx.shape[0]
    try:
        graph, colours = tanner(Hz, Hx) if raw is None else raw
        iso, mapping, _ = graph.isomorphic_bliss(
            graph, return_mapping_12=True, color1=colours, color2=[0] * n + [2] * m + [1] * m
        )
    except Exception:
        return None
    if not iso:
        return None
    img = [int(v) for v in mapping[:n]]
    if sorted(img) != list(range(n)):
        return None
    for source, target in ((Hz, Hx), (Hx, Hz)):
        rows = {row.tobytes() for row in np.packbits(target, axis=1)}
        if not all(row.tobytes() in rows for row in np.packbits(source[:, np.argsort(img)], axis=1)):
            return None
    return img
