"""Console progress for colorize(verbose=True). Everything goes to stderr.

Iterative solvers report a residual each iteration, so their bar measures
digits of residual reduction (from 1 down to tol) and tqdm extrapolates an
ETA from that. The direct solver is one opaque call, so its bar only ticks
with wall time; given an estimate (e.g. how long the previous channel took)
it shows the percentage and time remaining.
"""
import math
import sys
import threading
import time
from contextlib import contextmanager, nullcontext

from tqdm import tqdm


def info(msg):
    print(msg, file=sys.stderr, flush=True)


@contextmanager
def stage(name, enabled=True):
    """Print how long a setup step took."""
    if not enabled:
        yield
        return
    print(f"{name}...", end="", file=sys.stderr, flush=True)
    t0 = time.perf_counter()
    yield
    print(f" {time.perf_counter() - t0:.2f}s", file=sys.stderr, flush=True)


def solve_bar(desc, method, tol, maxiter, estimate=None, enabled=True):
    """Context manager yielding a `callback` for `solve` (None if not needed)."""
    if not enabled:
        return nullcontext(None)
    if method == "direct":
        return _timed_bar(desc, estimate)
    return _residual_bar(desc, tol, maxiter)


@contextmanager
def _residual_bar(desc, tol, maxiter):
    total = math.log10(1 / tol)
    bar = tqdm(total=total, desc=desc, file=sys.stderr, leave=True,
               bar_format="{desc}: {percentage:3.0f}%|{bar}| "
                          "{n:.1f}/{total:.0f} digits [{elapsed}<{remaining}{postfix}]")

    def callback(it, res):
        digits = total if res <= 0 else min(max(-math.log10(res), 0.0), total)
        bar.set_postfix_str(f"it {it}/{maxiter}, res {res:.1e}", refresh=False)
        # Keep it monotone: BiCGSTAB's residual can go back up.
        bar.update(max(digits - bar.n, 0))

    try:
        yield callback
    finally:
        bar.refresh()
        bar.close()


@contextmanager
def _timed_bar(desc, estimate):
    if estimate:
        fmt = "{desc}: {percentage:3.0f}%|{bar}| [{elapsed}<{remaining}, est. from previous channel]"
    else:
        fmt = "{desc}: {elapsed} elapsed (the direct solver reports no progress)"
    bar = tqdm(total=estimate, desc=desc, file=sys.stderr, bar_format=fmt)
    t0 = time.perf_counter()
    stop = threading.Event()

    def tick():
        # SuperLU releases the GIL, so this keeps running during the solve.
        while not stop.wait(0.2):
            elapsed = time.perf_counter() - t0
            bar.n = min(elapsed, 0.99 * estimate) if estimate else elapsed
            bar.refresh()

    thread = threading.Thread(target=tick, daemon=True)
    thread.start()
    try:
        yield None
    finally:
        stop.set()
        thread.join()
        bar.n = estimate if estimate else time.perf_counter() - t0
        bar.refresh()
        bar.close()
