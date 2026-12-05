"""Task 2: the continuous limit, the two pure equilibria, the jointly optimal pair, and the
finite-n equilibrium converging to them.

Every claim of sections 3 to 6 is checked against a brute-force maximization on a fine grid, so
that no first-order condition is taken on trust.

Run:  python3 scripts/verify_continuous.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import core, finite, macros                           # noqa: E402


def brute_max(f, lo, hi, rounds=7, points=20001):
    """The maximizer of f on [lo, hi] by repeated grid refinement, to machine-ish precision."""
    for _ in range(rounds):
        zs = np.linspace(lo, hi, points)
        vals = np.array([f(z) for z in zs])
        i = int(np.argmax(vals))
        lo = zs[max(i - 1, 0)]
        hi = zs[min(i + 1, points - 1)]
    return 0.5 * (lo + hi), f(0.5 * (lo + hi))


def main():
    out = {}

    # --- the two payoff functions against the discrete limit -----------------------------
    print('the continuous limit, read off the finite-n formulas:')
    x, y = 0.2, 0.55
    for n in (100, 1000, 10000, 100000):
        r, s = max(2, int(round(x * n))), int(round(y * n))
        p1 = float(core.win_prob_from_closed(n, r, s))
        p2 = float(core.win_prob_from_closed(n, s, r))
        print('  n = %6d: P1 = %.6f (limit %.6f), P2 = %.6f (limit %.6f)'
              % (n, p1, core.pi_leader(x, y), p2, core.pi_follower(y, x)))

    # --- the classical benchmark ----------------------------------------------------------
    zb, vb = brute_max(lambda z: core.pi_leader(z, 1.0 - 1e-15), 1e-6, 0.999999)
    print()
    print('monopsony benchmark: argmax z ln(1/z) = %.8f (1/e = %.8f), value %.8f'
          % (zb, 1 / math.e, vb))

    # --- the leader's best response -------------------------------------------------------
    print()
    print("leader's best response R(y) = y/e, checked by brute force:")
    worst = 0.0
    for yy in np.linspace(0.05, 0.999, 40):
        zb, _ = brute_max(lambda z: core.pi_leader(z, yy), 1e-9, yy - 1e-12)
        worst = max(worst, abs(zb - yy / math.e))
    print('  worst |argmax - y/e| over y in [0.05, 0.999]: %.3e' % worst)
    out['csLeaderBrError'] = '%.1e' % worst

    # --- the follower's best response -----------------------------------------------------
    print("follower's best response solves ln y = x/y - 1, checked by brute force:")
    worst = 0.0
    for xx in np.linspace(0.01, 0.95, 40):
        zb, _ = brute_max(lambda z: core.pi_follower(z, xx), xx + 1e-12, 1.0)
        worst = max(worst, abs(zb - core.follower_br(xx)))
    print('  worst |argmax - S(x)| over x in [0.01, 0.95]: %.3e' % worst)
    out['csFollowerBrError'] = '%.1e' % worst

    # --- the pure equilibrium -------------------------------------------------------------
    xs, ys, p1, p2 = core.nash_pair()
    print()
    print('the pure equilibrium:')
    print('  y* = e^{1/e-1} = %.10f, x* = y*/e = %.10f' % (ys, xs))
    print('  fixed point check: R(y*) - x* = %.3e, S(x*) - y* = %.3e'
          % (core.leader_br(ys) - xs, core.follower_br(xs) - ys))
    print('  Pi_1 = %.10f (equal to x*: difference %.3e), Pi_2 = %.10f, total %.10f'
          % (p1, p1 - xs, p2, p1 + p2))
    print('  the follower does better by %.4f, a factor of %.4f' % (p2 - p1, p2 / p1))

    # the two humps at the equilibrium point: each player's best within each role
    print()
    print('the two local maxima at the equilibrium point (section 4):')
    for who, opp in (('player at x*, opponent at y*', ys), ('player at y*, opponent at x*', xs)):
        zl, vl = brute_max(lambda z: core.pi_leader(z, opp), 1e-9, opp - 1e-12)
        zf, vf = brute_max(lambda z: core.pi_follower(z, opp), opp + 1e-12, 1.0)
        print('  %s: lead at %.6f for %.6f, follow at %.6f for %.6f -> prefers to %s'
              % (who, zl, vl, zf, vf, 'lead' if vl > vf else 'follow'))
        if opp == ys:
            out['csHumpLeadAtEq'], out['csHumpFollowAtEq'] = macros.fmt(vl), macros.fmt(vf)
            out['csHumpFollowArgAtEq'] = macros.fmt(zf)
        else:
            out['csHumpLeadAgainstX'] = macros.fmt(vl)
            out['csHumpLeadArgAgainstX'] = macros.fmt(zl)

    # --- no symmetric pure equilibrium ----------------------------------------------------
    print()
    gain = []
    for t in np.linspace(0.02, 0.98, 97):
        _, vl = brute_max(lambda z: core.pi_leader(z, t), 1e-9, t - 1e-12)
        _, vf = brute_max(lambda z: core.pi_follower(z, t), t + 1e-12, 1.0)
        gain.append(max(vl, vf))
    print('no symmetric pure equilibrium: matching the opponent pays 0, while the best deviation '
          'pays at least %.4f over t in [0.02, 0.98]' % min(gain))
    out['csSymmetricPureWorstDeviation'] = macros.fmt(min(gain))

    # --- the jointly optimal pair ---------------------------------------------------------
    xc, yc, pc1, pc2, Wc, roots = core.joint_optimum()
    Wn = core.welfare(xs, ys)
    print()
    print('the jointly optimal pair (section 6):')
    print('  roots of ln y = 2y/e - 1: %s' % ', '.join('%.6f' % r for r in roots))
    print('  x^c = %.6f, y^c = %.6f, W = %.6f, split (%.6f, %.6f)' % (xc, yc, Wc, pc1, pc2))
    # brute force over the whole square, as a check on the first-order conditions
    grid = np.linspace(1e-4, 1 - 1e-9, 4001)
    best = (-1, None)
    for i, a in enumerate(grid):
        b = grid[grid > a]
        if len(b) == 0:
            continue
        w = 2 * a * np.log(b) - a * math.log(a) - b * np.log(b)
        j = int(np.argmax(w))
        if w[j] > best[0]:
            best = (w[j], (a, b[j]))
    print('  brute force over the square: W = %.6f at (%.4f, %.4f)' % (best[0], *best[1]))
    print('  Nash total %.6f, committed total %.6f, a gain of %.3f per cent'
          % (Wn, Wc, 100 * (Wc / Wn - 1)))
    print('  not time consistent: against y^c the leader wants %.6f, not %.6f'
          % (core.leader_br(yc), xc))
    print('  and against x^c the follower wants %.6f, not %.6f' % (core.follower_br(xc), yc))

    coin = 0.5 * (p1 + p2)
    naive_y = 0.5 * p2
    naive_x = 0.5 * p1
    print()
    print('coordination: public coin pays %.6f each; the naive two-point mix pays %.6f to play y* '
          'and %.6f to play x*, average %.6f' % (coin, naive_y, naive_x,
                                                 0.5 * (naive_x + naive_y)))

    # --- the finite-n equilibrium ----------------------------------------------------------
    print()
    print('the finite-n equilibrium on the integer grid of thresholds:')
    print('   n     r    s    r/n      s/n      Pi_1      Pi_2      total   #equilibria')
    rows = []
    for n in (10, 20, 50, 100, 500):
        A = finite.payoff_matrix(n)
        eqs = finite.pure_equilibria(n, A)
        low = [e for e in eqs if e[0] < e[1]]
        assert low, 'no equilibrium with r < s at n = %d' % n
        r, s, a, b = low[0]
        rows.append((n, r, s, a, b))
        print('  %4d  %4d %4d  %.5f  %.5f  %.6f  %.6f  %.6f   %d'
              % (n, r, s, r / n, s / n, a, b, a + b, len(eqs)))
    print('  continuous limit:    %.5f  %.5f  %.6f  %.6f  %.6f'
          % (xs, ys, p1, p2, p1 + p2))

    for n, r, s, a, b in rows:
        out['csFinR%d' % n] = str(r)
        out['csFinS%d' % n] = str(s)
        out['csFinPiOne%d' % n] = macros.fmt(a)
        out['csFinPiTwo%d' % n] = macros.fmt(b)

    out.update({
        # the asymmetric pure equilibrium
        'csXstar': macros.fmt(xs),               # x* = y*/e, the leader's threshold
        'csYstar': macros.fmt(ys),               # y* = e^{1/e-1}, the follower's threshold
        'csNashLead': macros.fmt(p1),            # the leader's payoff at the pure equilibrium
        'csNashFollow': macros.fmt(p2),          # the follower's payoff there
        'csNashTotal': macros.fmt(Wn),           # their sum
        'csNashTotalSix': macros.fmt(Wn, 6),
        'csJointX': macros.fmt(xc),              # the jointly optimal lower threshold
        'csJointY': macros.fmt(yc),              # the jointly optimal upper threshold
        'csJointTotal': macros.fmt(Wc),          # the jointly optimal total
        'csCoinPayoff': macros.fmt(coin),        # each employer's share under a public coin
        'csPiLeader': macros.fmt(p1),
        'csPiFollower': macros.fmt(p2),
        'csXstarSix': macros.fmt(xs, 6),
        'csYstarSix': macros.fmt(ys, 6),
        'csXjoint': macros.fmt(xc),
        'csYjoint': macros.fmt(yc),
        'csWjoint': macros.fmt(Wc),
        'csPiJointLeader': macros.fmt(pc1),
        'csPiJointFollower': macros.fmt(pc2),
        'csCommitmentGain': '%.1f' % (100 * (Wc / Wn - 1)),
        'csBrAtJoint': macros.fmt(core.leader_br(yc)),
        'csFollowerBrAtJoint': macros.fmt(core.follower_br(xc)),
        'csCoin': macros.fmt(coin),
        'csCoinCommitted': macros.fmt(0.5 * Wc),
        'csNaiveY': macros.fmt(naive_y),
        'csNaiveX': macros.fmt(naive_x),
        'csNaiveMean': macros.fmt(0.5 * (naive_x + naive_y)),
        'csMonopsony': macros.fmt(1 / math.e),
        'csInvE': macros.fmt(1 / math.e),
    })
    macros.write_part('continuous', out)


if __name__ == '__main__':
    main()
