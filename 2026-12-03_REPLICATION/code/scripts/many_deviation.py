"""The m-employer profile of the recursion rho_j = exp(rho_{j-1} - 1): does any employer gain by
moving her threshold past a rival's?

The first-order conditions behind the recursion make each threshold x_j the best one between its
two neighbours x_{j-1} and x_{j+1}. They do not say that employer j cannot do better by placing
her threshold in another interval. With the other m - 1 thresholds fixed, a threshold z placed
between two adjacent ones p < q (with 0 and 1 as the outer ends) pays

    (z - p) ln(q / z),

because the deviator hires the best applicant alone when he arrives in [z, q) and the candidate
before him arrived in [p, z). The expression is strictly concave in z on (p, q), so its maximum
is found exactly: for p = 0 it is q/e, at z = q/e, and otherwise it is at the root of
ln(q/z) = (z - p)/z, bracketed by (p, q). A threshold equal to a rival's is contested at every
offer and pays no more than the limit of the expression at that end, so the suprema over the open
intervals cover every deviation.

For each m the script reports the smallest ratio, over employers j and over the intervals other
than her own, of her equilibrium payoff to the best payoff she can obtain there. A ratio above one
for every j means that no employer gains by any move past a rival. The own interval is included
as a check: there the maximum must be the equilibrium payoff itself.

Run:  python3 scripts/many_deviation.py
"""
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import macros                                          # noqa: E402

M_MAX = 500


def profile(m):
    """Thresholds x_0 = 0 < x_1 < ... < x_m < x_{m+1} = 1 and payoffs Pi_1..Pi_m."""
    rho = [0.0]
    for _ in range(m):
        rho.append(math.exp(rho[-1] - 1.0))
    x = [0.0] * (m + 2)
    x[m + 1] = 1.0
    for j in range(m, 0, -1):
        x[j] = rho[j] * x[j + 1]
    pi = [x[j] * (1.0 - rho[j - 1]) ** 2 for j in range(1, m + 1)]
    return x, pi


def interval_max(p, q):
    """max over z in (p, q) of (z - p) ln(q/z)."""
    if p == 0.0:
        return q / math.e
    z = brentq(lambda z: math.log(q / z) - (z - p) / z, p, q, xtol=1e-16, rtol=1e-15)
    return (z - p) * math.log(q / z)


def main():
    print('   m    smallest ratio of equilibrium payoff to best payoff past a rival   (employer j)'
          '   own-interval check')
    worst = (math.inf, None, None)
    own_err = 0.0
    ratios = {}
    for m in range(2, M_MAX + 1):
        x, pi = profile(m)
        # the best payoff in each interval (x_i, x_{i+1}) of the profile, i = 0..m
        val = [interval_max(x[i], x[i + 1]) for i in range(m + 1)]
        # running maxima from the left and from the right, to leave out two intervals at a time
        left = [0.0] * (m + 2)                               # left[i] = max(val[0..i-1])
        for i in range(m + 1):
            left[i + 1] = max(left[i], val[i])
        right = [0.0] * (m + 2)                              # right[i] = max(val[i..m])
        for i in range(m, -1, -1):
            right[i] = max(right[i + 1], val[i])
        small, who = math.inf, None
        for j in range(1, m + 1):
            # with x_j removed, the intervals are those of the profile except (x_{j-1}, x_j) and
            # (x_j, x_{j+1}), which merge into her own interval (x_{j-1}, x_{j+1})
            own = interval_max(x[j - 1], x[j + 1])
            own_err = max(own_err, abs(own - pi[j - 1]) / pi[j - 1])
            elsewhere = max(left[j - 1], right[j + 1])
            r = pi[j - 1] / elsewhere
            if r < small:
                small, who = r, j
        ratios[m] = small
        if small < worst[0]:
            worst = (small, m, who)
        if m <= 10 or m in (20, 50, 100, 200, 500):
            print('  %3d   %.6f   (j = %d)   %.1e' % (m, small, who, own_err))
    print('smallest ratio over m = 2..%d: %.4f, attained by employer %d' % (M_MAX, worst[0], worst[2]))
    print('largest relative error of the own-interval maximum against Pi_j: %.1e' % own_err)
    if worst[0] <= 1.0:
        raise SystemExit('a profitable move past a rival exists')
    if own_err > 1e-9:
        raise SystemExit('the own-interval maximum does not reproduce the equilibrium payoff')
    spread = max(ratios.values()) - min(ratios.values())
    print('the smallest ratio is the same at every m to within %.1e; (e - 1)^2 = %.6f'
          % (spread, (math.e - 1.0) ** 2))
    out = {
        'csLeapMaxM': str(M_MAX),
        'csLeapMinRatio': macros.fmt(worst[0], 2),
    }
    macros.write_history_many('many_deviation', out)


if __name__ == '__main__':
    main()
