"""Lower-bound search for codes whose qubits all have column weight at least 5. When the column weights differ, the
qubit order is split into stages, one for the heaviest qubits and one for each connected component of the others; when
two consecutive components are isomorphic, the subtree of the second is copied from that of the first with qubits and
checks relabelled (heavy_columns.remap). The runner calls levels.run() on such codes."""
