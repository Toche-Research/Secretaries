"""Task 1: verify the exact finite-n formulas of section 2.

Three independent computations of the same probabilities are compared:

  closed     the closed forms P_1(r,s) = ((r-1)/n)(H_{s-2}-H_{r-2}) and
             P_2(s,r) = ((s-r)/n)(H_{n-1}-H_{s-2});
  sum        a direct double sum over the position k of the overall best and the position v of the
             best of the first k-1, using only the bookkeeping rule "the takers of candidate k are
             the thresholds in (v,k]";
  count      an exhaustive count over all n! orders with the two rules actually played out, in
             exact rational arithmetic (n <= 8);
  simulated  Monte Carlo on random orders, the rules played out.

Run:  python3 scripts/verify_finite_n.py
"""
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import core, macros                                   # noqa: E402


def main():
    rng = np.random.default_rng(20261026)
    worst_sum = (0.0, None)
    worst_count = (0.0, None)
    worst_mc = (0.0, None)
    edge = []

    # --- the closed forms against the double sum, over a wide grid -------------------------
    ns = [2, 3, 4, 5, 6, 7, 8, 10, 12, 17, 25, 40, 60, 100]
    checked = 0
    for n in ns:
        for r in range(1, n + 1):
            for s in range(r + 1, n + 1):
                a = core.win_prob_exact(n, r, s, exact=True)
                b = core.win_prob_exact(n, s, r, exact=True)
                c1 = core.P1_closed(n, r, s, exact=True)
                c2 = core.P2_closed(n, s, r, exact=True)
                checked += 2
                d1, d2 = abs(float(a - c1)), abs(float(b - c2))
                if r == 1 and d1 > 1e-15:
                    edge.append((n, r, s, float(a), float(c1)))
                else:
                    if d1 > worst_sum[0]:
                        worst_sum = (d1, ('P1', n, r, s, float(a), float(c1)))
                if d2 > worst_sum[0]:
                    worst_sum = (d2, ('P2', n, r, s, float(b), float(c2)))
    print('closed forms vs the double sum: %d probabilities checked over n in %s' % (checked, ns))
    print('  worst discrepancy away from r=1: %.3e  %s' % worst_sum)
    print('  r=1 cases where the closed form fails: %d (all of them: formula 0, truth 1/n)'
          % len(edge))
    for e in edge[:4]:
        print('    n=%d r=%d s=%d: truth %.6f, closed form %.6f' % e)

    # --- exhaustive enumeration of all n! orders, exact rationals -------------------------
    print()
    print('exhaustive enumeration of all n! orders, exact rational arithmetic:')
    for n in range(2, 9):
        bad = 0.0
        badat = None
        for r in range(1, n + 1):
            for s in range(r + 1, n + 1):
                p1, p2, coll, none = core.enumerate_pair(n, r, s)
                f1 = core.win_prob_from_closed(n, r, s, exact=True)
                f2 = core.win_prob_from_closed(n, s, r, exact=True)
                if p1 != f1 or p2 != f2:
                    d = max(abs(float(p1 - f1)), abs(float(p2 - f2)))
                    if d > bad:
                        bad, badat = d, (r, s, p1, f1, p2, f2)
                # the four outcomes must exhaust the sample space
                assert p1 + p2 + coll + none == 1
                if bad > worst_count[0]:
                    worst_count = (bad, (n,) + badat)
        print('  n = %d: all %d threshold pairs reproduced exactly'
              % (n, n * (n - 1) // 2) if bad == 0.0
              else '  n = %d: WORST %.3e at %s' % (n, bad, badat))

    # a couple of exact values worth quoting
    e45 = core.enumerate_pair(5, 2, 3)
    print('  n=5, (r,s)=(2,3) exactly: P1 = %s, P2 = %s, collision = %s, nobody = %s'
          % tuple(str(z) for z in e45))

    # --- Monte Carlo ----------------------------------------------------------------------
    print()
    trials = 400000
    for n in [10, 20, 50, 100]:
        pairs = [(r, s) for r in range(1, n, max(1, n // 7))
                 for s in range(r + 1, n + 1, max(1, n // 7))]
        pairs = [p for p in pairs if p[0] < p[1]][:40]
        sim = core.simulate_grid(n, pairs, trials, rng)
        w = 0.0
        wat = None
        for (r, s), (f1, f2) in sim.items():
            t1 = float(core.win_prob_from_closed(n, r, s))
            t2 = float(core.win_prob_from_closed(n, s, r))
            for f, t, lab in ((f1, t1, 'P1'), (f2, t2, 'P2')):
                d = abs(f - t)
                if d > w:
                    w, wat = d, (lab, n, r, s, f, t)
        se = 0.5 / np.sqrt(trials)
        print('Monte Carlo, n = %3d, %d trials: worst |freq - formula| = %.5f (%.2f standard '
              'errors), at %s' % (n, trials, w, w / se, wat))
        if w > worst_mc[0]:
            worst_mc = (w, wat)

    # the headline check: the equilibrium pair at n = 100, many trials
    n = 100
    pair = (20, 53)
    sim = core.simulate_grid(n, [pair], 2000000, rng)[pair]
    t1 = float(core.win_prob_from_closed(n, *pair))
    t2 = float(core.win_prob_from_closed(n, pair[1], pair[0]))
    print()
    print('n = 100, (r,s) = (20,53), 2,000,000 orders: simulated (%.5f, %.5f) against formula '
          '(%.5f, %.5f)' % (sim[0], sim[1], t1, t2))

    macros.write_part('finite_n', {
        'csWorstClosedVsSum': '%.1e' % worst_sum[0],
        'csWorstEnumeration': '0' if worst_count[0] == 0.0 else '%.1e' % worst_count[0],
        'csWorstMonteCarlo': macros.fmt(worst_mc[0], 4),
        'csMonteCarloTrials': '400{,}000',
        'csEnumMaxN': '8',
    })


if __name__ == '__main__':
    main()
