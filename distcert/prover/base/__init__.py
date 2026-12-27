"""Trellis dynamic programming and binary linear algebra for the lower-bound prover.

dp_root closes a whole level at the root with CLOSE_DP; trellis and trellis_layout build the qubit orders and the
minimal-span bases it needs, learned computes the logical class labels of a sector, and lowwidth holds the bit-vector
algebra on Python integers that prover/wide_rows.py uses."""
