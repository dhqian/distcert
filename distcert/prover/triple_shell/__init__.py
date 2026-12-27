"""Lower-bound search for codes in which every qubit has column weight 3, every check row has weight 8 and two rows
share at most one qubit. Its extra checks are the sums of two rows that share a qubit and, for small codes, halo checks
(a row plus one other row through each of its qubits). The runner calls levels.solve() on such codes."""
