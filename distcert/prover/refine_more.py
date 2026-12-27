"""Two further automorphism searches by colour refinement (refine_automorphisms), used by the runner. thin() colours the
qubits with tint, maps one qubit of the rarest colour onto the others of that colour and succeeds when they form a
single orbit and there are at most n/8 orbits; swaps() maps the first member of the largest colour class onto the others
and succeeds when the orbits are exactly the colour classes. Both return the permutations and the orbit labels, or
None."""

import numpy as np
from . import refine_automorphisms
from .initial_colours import tint


def swaps(check, stab, colors):
    classes, counts = np.unique(colors, return_counts=True)
    size = int(counts.max())
    if size < 3 or size > 6 or not np.all((counts == 1) | (counts == size)):
        return None
    sources = np.flatnonzero(colors == classes[np.argmax(counts)])
    patterns = [refine_automorphisms.paint(*check[:2], *stab[:2], colors, int(point), 5) for point in sources]
    perms = []
    for pattern in patterns[1:]:
        perm = refine_automorphisms.component_match(patterns[0], pattern)
        if (
            not len(perm)
            or not refine_automorphisms.preserves(perm, check)
            or not refine_automorphisms.preserves(perm, stab)
        ):
            return None
        perms.append(perm)
    _, labels = refine_automorphisms.orbit_generators(np.stack(perms))
    if len(np.unique(labels)) == len(classes):
        return perms, labels
    return None


def thin(check, stab):
    degree = np.diff(check[2])
    initial = tint(check, stab, int(degree.max()), 3)
    sparse = check[:2] + stab[:2]
    keys = initial
    classes, counts = np.unique(keys, return_counts=True)
    candidates = np.flatnonzero(keys == classes[np.argmin(counts)])
    if len(candidates) < 8:
        return None
    root = int(candidates[0])
    pattern = refine_automorphisms.paint(*sparse, keys, root, 3)
    perms = []
    labels = np.arange(len(degree))
    for other in candidates[1:10]:
        if labels[root] == labels[other]:
            continue
        target = refine_automorphisms.paint(*sparse, keys, int(other), 3)
        perm = refine_automorphisms.match(pattern, target)
        if not len(perm):
            return None
        if refine_automorphisms.preserves(perm, check) and refine_automorphisms.preserves(perm, stab):
            perms.append(perm)
            _, labels = refine_automorphisms.orbit_generators(np.stack(perms))
            if np.all(labels[candidates] == labels[root]) and len(np.unique(labels)) <= len(labels) // 8:
                return perms, labels
    return None
