"""The finite-n game on the integer grid of thresholds, fast enough for n in the hundreds.

The entries are the closed forms of section 2, which scripts/verify_finite_n.py has checked against
a direct double sum, against exhaustive enumeration of all n! orders in exact arithmetic, and
against Monte Carlo. The one exception the checks turned up is built in here: at r = 1 the closed
form returns 0 and the truth is 1/n, because the overall best can sit at position 1, where the
employer with threshold 1 takes it and the other is not yet active.
"""
import numpy as np


def harmonic_table(n):
    """Hh with Hh[m+1] = H_m for m = -1, 0, 1, ..., n, so that H_{r-2} is Hh[r-1]."""
    hh = np.zeros(n + 2)
    hh[2:] = np.cumsum(1.0 / np.arange(1, n + 1))
    return hh


def payoff_matrix(n):
    """A[t-1, u-1]: the probability that threshold t alone names the overall best, against u."""
    hh = harmonic_table(n)
    t = np.arange(1, n + 1)[:, None]
    u = np.arange(1, n + 1)[None, :]
    lower = (t - 1) / n * (hh[u - 1] - hh[t - 1])        # t < u: the leader
    upper = (t - u) / n * (hh[n] - hh[t - 1])            # t > u: the follower
    A = np.where(t < u, lower, upper)
    A[0, 1:] = 1.0 / n                                   # the r = 1 exception
    np.fill_diagonal(A, 0.0)
    return A


def pure_equilibria(n, A=None):
    """Every pure Nash equilibrium (t, u) of the finite-n two-employer game, t != u."""
    A = payoff_matrix(n) if A is None else A
    eqs = []
    br = [np.where(A[:, u] >= A[:, u].max() - 1e-15)[0] for u in range(n)]
    for u in range(n):
        for t in br[u]:
            if u in br[t] and t != u:
                eqs.append((t + 1, u + 1, A[t, u], A[u, t]))
    return eqs
