"""tmcore: standalone core of the thermo-mechanical phase-field PINN method.

One staggered fixed-load-AM route only: thermal network (x, y) -> T, exact
roller/anchor mechanics network (x, y) -> (u, v), separate phase network
(x, y) -> alpha on a P2 discretization, AT2 phase energy with dual history
and Anderson-accelerated AM.  See docs/method.md for the method spec.
"""

__version__ = "0.1.0"
