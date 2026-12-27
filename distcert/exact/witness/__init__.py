"""Witness search of the exact mode: light nontrivial logical operators, which give the upper bounds.

restartable.search looks for them in one sector by sampling information sets, combining a few systematic kernel
vectors, searching restricted and symmetry-folded subcodes, and lightening candidates by adding stabilizers.
witness_clock runs it in short slices between the certificate writes of the proof search.
"""
