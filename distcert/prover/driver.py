"""Entry module of the lower-bound prover (LOWER_ENTRY in distcert/_programs.py). solve() runs runner.solve with a
context whose proof and submit calls stop the search once the time budget is used up; warmup() compiles the kernels
in advance."""

from . import runner

from . import wide_rows


def warmup(ctx):
    runner.warmup(ctx)
    wide_rows.warm()


class _StopSearch(Exception):
    pass


class _Budget:
    def __init__(self, ctx):
        self._ctx = ctx

    def __getattr__(self, name):
        return getattr(self._ctx, name)

    def _check(self):
        if self._ctx.time_left() <= 0:
            raise _StopSearch

    def proof(self, data):
        self._check()
        self._ctx.proof(data)

    def submit(self, support):
        self._check()
        return self._ctx.submit(support)

    def submit_if_better(self, support):
        self._check()
        return self._ctx.submit_if_better(support)


def solve(Hx, Hz, sector, ctx):
    try:
        runner.solve(Hx, Hz, sector, _Budget(ctx))
    except _StopSearch:
        # The checker accepts stream prefixes and only credits completed levels.
        return
