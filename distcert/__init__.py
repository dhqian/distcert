"""distcert: certified bounds on the minimum distance of CSS quantum codes.

    from distcert import compute_distance, upper_bound, lower_bound
    result = compute_distance(Hx, Hz, time_limit=100)    # both bounds; exact when they meet
    upper_bound(Hx, Hz, time_limit=10)                    # light logical operators only
    lower_bound(Hx, Hz, time_limit=100)                   # certified lower bounds only

See README.md for the command line (`python -m distcert`) and docs/certificates.md for the certificates.
"""

from .api import Result, UpperResult, compute_distance, lower_bound, upper_bound, verify_certificates, warmup

__version__ = "0.1.0"
__all__ = [
    "Result",
    "UpperResult",
    "compute_distance",
    "upper_bound",
    "lower_bound",
    "verify_certificates",
    "warmup",
    "__version__",
]
