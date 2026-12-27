"""Run the three modes of distcert on the toric code of size L x L (n = 2 L^2, k = 2, d = L).

    python examples/quickstart.py [L]

The first run compiles the numba kernels of the three modes (up to half an hour); later runs take seconds.
"""

import sys

import numpy as np

from distcert import compute_distance, lower_bound, upper_bound


def toric_code(L):
    """Check matrices of the L x L toric code: qubits on edges, X checks on vertices, Z checks on plaquettes."""
    n = 2 * L * L
    h = lambda x, y: (x % L) * L + (y % L)  # noqa: E731  horizontal edge at (x, y)
    v = lambda x, y: L * L + (x % L) * L + (y % L)  # noqa: E731  vertical edge at (x, y)
    Hx = np.zeros((L * L, n), dtype=np.uint8)
    Hz = np.zeros((L * L, n), dtype=np.uint8)
    for x in range(L):
        for y in range(L):
            for q in (h(x, y), h(x, y - 1), v(x, y), v(x - 1, y)):
                Hx[x * L + y, q] ^= 1
            for q in (h(x, y), h(x + 1, y), v(x, y), v(x, y + 1)):
                Hz[x * L + y, q] ^= 1
    return Hx, Hz


def main():
    L = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    Hx, Hz = toric_code(L)
    print(f"toric code L = {L}: n = {Hx.shape[1]}, expected d = {L}")

    r = compute_distance(Hx, Hz, time_limit=10)
    print(
        f"exact mode: {r.lower} <= d <= {r.upper}, exact = {r.exact}, "
        f"search {r.seconds:.2f} s, certificate check {r.check_seconds:.2f} s"
    )
    if r.logical:
        sector, qubits = r.logical
        print(f"  a lightest logical operator: sector {sector}, qubits {qubits}")

    u = upper_bound(Hx, Hz, time_limit=5)
    print(f"upper mode: d <= {u.upper}")

    l = lower_bound(Hx, Hz, time_limit=10)
    print(f"lower mode: d >= {l.lower} (certified)")


if __name__ == "__main__":
    main()
