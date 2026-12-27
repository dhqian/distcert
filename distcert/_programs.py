"""Names of the entry modules of the three searches, which api.py imports.

The exact entry module (in exact/) provides solve(Hx, Hz, ctx) and warmup(ctx); the upper-bound entry module (in
upper_search/) and the lower-bound entry module (in prover/) provide solve(Hx, Hz, sector, ctx) and warmup(ctx).
"""

UPPER_ENTRY = "driver"
LOWER_ENTRY = "driver"
EXACT_ENTRY = "driver"
