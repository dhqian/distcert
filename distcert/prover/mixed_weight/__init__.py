"""Bit-parallel packing search for check matrices with qubits of column weight 3 and heavier qubits, in which every
row contains six qubits of weight 3. Its header declares the symmetries and, as extra checks, sums of two rows that
share a qubit and shell checks; its tree search closes nodes by CLOSE_STAB, CLOSE_PACK and CLOSE_LP. The runner calls
run_short() and prover.packing calls run()."""

from .levels import run, run_short, warmup

__all__ = ["run", "run_short", "warmup"]
