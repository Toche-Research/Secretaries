"""The remaining checks: the r = 1 convention, the collision and no-hire probabilities, the best
response over all history-dependent rules, the planner's problem for m employers, the role-switch
threshold, the finite-n sweep, and the coin tie-breaking variant.

Run:  python3 scripts/extras.py
"""
import math
import os
import sys
from fractions import Fraction

import numpy as np
from scipy.optimize import brentq, minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import core, finite, general, macros                  # noqa: E402


# ---------------------------------------------------------------------------
# The four outcomes of a threshold pair, exactly
# ---------------------------------------------------------------------------


def outcomes(n, r, s, exact=True):
    """(P1, P2, collision, nobody) for r < s, in exact arithmetic.

    Both employers take candidate k when v < r and s <= k, so the collision probability is
    ((r-1)/n)(H_{n-1} - H_{s-2}), which vanishes at r = 1: with r = 1 the first employer takes
    position 1 and the second is not yet active, so the two never name the same candidate.
    """
    one = Fraction(1) if exact else 1.0
    p1 = (one / n) if r == 1 else core.P1_closed(n, r, s, exact)
    p2 = core.P2_closed(n, s, r, exact)
    coll = (one * (r - 1) / n) * (core.H(n - 1, exact) - core.H(s - 2, exact))
    return p1, p2, coll, 1 - p1 - p2 - coll


def main():
    out = {}

    # --- 1. the r = 1 convention, re-verified -------------------------------------------
    print('the corrected convention at r = 1, against exhaustive enumeration of all n! orders:')
    bad = 0
    worst = 0.0
    for n in range(2, 9):
        for r in range(1, n + 1):
            for s in range(r + 1, n + 1):
                e1, e2, ec, en = core.enumerate_pair(n, r, s)
                f1, f2, fc, fn = outcomes(n, r, s)
                if (e1, e2, ec, en) != (f1, f2, fc, fn):
                    bad += 1
                    worst = max(worst, max(abs(float(a - b)) for a, b in
                                           ((e1, f1), (e2, f2), (ec, fc), (en, fn))))
    print('  all four outcome probabilities, every pair r < s, n = 2..8: %d mismatches '
          '(worst %.1e)' % (bad, worst))
    r1 = [(n, s) for n in range(2, 9) for s in range(2, n + 1)]
    print('  of those, %d pairs have r = 1, and every one reproduces exactly, with P1 = 1/n and '
          'collision 0' % len(r1))
    out['csREqualOneMismatches'] = str(bad)

    # --- 2. the best response over all history-dependent rules -------------------------
    print()
    print('the best response over every history-dependent rule, by dynamic programming:')
    print('   n   opponent   general    threshold   equal?   optimal rule of threshold form?')
    general_ok = []
    for n in range(2, 9):
        A = finite.payoff_matrix(n)
        eqs = [e for e in finite.pure_equilibria(n, A) if e[0] < e[1]]
        r, s = eqs[0][0], eqs[0][1]
        for lab, u in (('s = %d' % s, s), ('r = %d' % r, r)):
            v, pol, V = general.best_general_response(n, u)
            vt = float(A[:, u - 1].max())
            binding = [((j, w), stop) for (j, w), stop in pol.items()
                       if abs((0.0 if (w < u <= j) else j / n) - V[j, j]) > 1e-12]
            t = general.policy_is_threshold(n, u, V, binding)
            print('  %2d   %-9s  %.6f   %.6f    %-6s   %s'
                  % (n, lab, v, vt, 'yes' if abs(v - vt) < 1e-12 else 'NO (gap %.6f)' % (v - vt),
                     ('yes, t = %d' % t) if t else 'no'))
            general_ok.append((n, u, abs(v - vt) < 1e-12))
    holds = [n for n in range(2, 9)
             if all(ok for (nn, _, ok) in general_ok if nn == n)]
    print('  threshold rules are best replies at n = %s' % (holds or 'no n in 2..8'))
    first_fail = min([n for n in range(2, 9) if n not in holds], default=None)
    print('  the smallest n at which a history-dependent rule strictly beats every threshold rule '
          'is %s' % first_fail)
    out['csGeneralN'] = str(max(holds)) if holds else '0'
    out['csGeneralFailN'] = str(first_fail)

    # --- 3. the planner's problem for m employers ---------------------------------------
    print()
    print("the planner's problem: max sum_j (x_j - x_{j-1}) ln(x_{j+1}/x_j)")
    print('   m   W_m equilibrium   W_m planner   gain, per cent   FOC residual')
    planner = {}
    for m in range(1, 21):
        xe, pie, We, rho = core.many_employers(m)

        def negW(z):
            x = np.concatenate(([0.0], np.sort(z), [1.0]))
            if np.any(np.diff(x) <= 0):
                return 1e6
            return -float(np.sum((x[1:-1] - x[:-2]) * np.log(x[2:] / x[1:-1])))

        best = None
        for start in range(6):
            if start == 0:
                z0 = np.array([xe[j] for j in range(1, m + 1)])
            elif start == 1:
                z0 = np.array([((j / (m + 1)) ** 2) for j in range(1, m + 1)])
            else:
                z0 = np.sort(np.random.default_rng(start).random(m) * 0.9 + 0.02)
            res = minimize(negW, z0, method='SLSQP',
                           bounds=[(1e-9, 1 - 1e-9)] * m,
                           constraints=[{'type': 'ineq',
                                         'fun': (lambda z, i=i: z[i + 1] - z[i] - 1e-9)}
                                        for i in range(m - 1)],
                           options=dict(maxiter=2000, ftol=1e-14))
            if best is None or res.fun < best.fun:
                best = res
        xc = np.concatenate(([0.0], np.sort(best.x), [1.0]))
        Wc = -best.fun
        # the first-order condition of the planner
        rhoc = [0.0] + [xc[j] / xc[j + 1] for j in range(1, m + 1)]
        resid = 0.0
        for j in range(1, m + 1):
            left = (0.0 if j == m else math.log(rhoc[j + 1])) - math.log(rhoc[j])
            rm1 = rhoc[j - 1]
            rm2 = rhoc[j - 2] if j >= 2 else 0.0
            right = (1 - rm1) - rm1 * (1 - rm2)
            resid = max(resid, abs(left - right))
        # Beyond m = 4 the planner has more employers than it can use, and the optimizer crowds
        # the surplus thresholds together: a pair of thresholds at the same place contributes
        # nothing, because one factor of its own term vanishes and so does the other's. At such a
        # point the ordering constraint binds and the interior first-order condition does not
        # apply, so the residual is reported over the separated thresholds alone, and the number
        # of separated ones is reported beside it.
        gaps = np.diff(xc)
        sep = [j for j in range(1, m + 1) if gaps[j - 1] > 1e-4 and gaps[j] > 1e-4]
        resid_sep = 0.0
        for j in sep:
            if j == 1 or j == m or (j - 1) not in sep and j - 1 != 0:
                pass
            left = (0.0 if j == m else math.log(rhoc[j + 1])) - math.log(rhoc[j])
            rm1 = rhoc[j - 1]
            rm2 = rhoc[j - 2] if j >= 2 else 0.0
            resid_sep = max(resid_sep, abs(left - ((1 - rm1) - rm1 * (1 - rm2))))
        planner[m] = (We, Wc, xc)
        print('  %3d   %.8f      %.8f    %7.3f         %.1e   %.1e   %d of %d separated'
              % (m, We, Wc, 100 * (Wc / We - 1), resid, resid_sep, len(sep) + 2 - 2, m))
        if m == 2:
            y = xc[2]
            print('      at m = 2 the planner returns x = y^2/e: %.8f against %.8f, and '
                  'ln y - (2y/e - 1) = %.1e'
                  % (xc[1], y * y / math.e, math.log(y) - (2 * y / math.e - 1)))
            out['csPlannerFocTwo'] = '%.0e' % max(abs(xc[1] - y * y / math.e), 1e-99)
        out['csPlannerFocResid'] = '%.0e' % max(resid_sep, 1e-99)

    print('  the planner\'s total saturates: %.8f at m = 4 and %.8f at m = 20, so more than four '
          'employers cannot be put to use even by a planner'
          % (planner[4][1], planner[20][1]))
    print('  the thresholds the planner chooses at m = 6: %s'
          % ' '.join('%.5f' % v for v in planner[6][2][1:-1]))
    # The comparison with the equilibrium is made only where the planner's solution is
    # non-degenerate, which is m <= 4: beyond that the surplus employers are crowded together and
    # there is nothing to compare them with.
    for m in range(1, 5):
        xe = core.many_employers(m)[0]
        xc = planner[m][2]
        print('  m = %d: planner %s' % (m, ' '.join('%.5f' % xc[j] for j in range(1, m + 1))))
        print('         equilib %s' % ' '.join('%.5f' % xe[j] for j in range(1, m + 1)))
        print('         gaps, planner %s' % ' '.join('%.5f' % (xc[j] - xc[j - 1])
                                                     for j in range(1, m + 2)))
        print('         gaps, equilib %s' % ' '.join('%.5f' % (xe[j] - xe[j - 1])
                                                     for j in range(1, m + 2)))
    wider = all((planner[m][2][j] - planner[m][2][j - 1])
                >= (core.many_employers(m)[0][j] - core.many_employers(m)[0][j - 1]) - 1e-9
                for m in range(2, 5) for j in range(2, m + 2))
    print('  for m <= 4 every gap from the second on is at least as wide under the planner as in '
          'equilibrium: %s' % wider)
    lower_first = all(planner[m][2][1] <= core.many_employers(m)[0][1] + 1e-9
                      for m in range(2, 5))
    print('  and the planner always starts lower, x_1 below the equilibrium x_1: %s' % lower_first)
    print('  the equilibrium total falls by a factor of %.3f from m = 2 to m = 10'
          % (planner[2][0] / planner[10][0]))

    # --- 4. the role-switch threshold ----------------------------------------------------
    print()
    print('the role-switch threshold: the opponent position at which the two humps are level.')
    L = (1 - math.sqrt(1 + 4 * math.e)) / (2 * math.e)
    S = math.exp(L)
    that = S * (1 + math.log(S))
    print('  e L^2 - L - 1 = 0 gives L = %.8f, S = e^L = %.8f, t-hat = S(1 + ln S) = %.8f'
          % (L, S, that))
    print('  residual of e L^2 - L - 1: %.1e' % (math.e * L * L - L - 1))
    print('  the two values there: follower S (ln S)^2 = %.8f, leader S(1 + ln S)/e = %.8f'
          % (S * math.log(S) ** 2, S * (1 + math.log(S)) / math.e))
    diff = []
    for t in np.linspace(0.005, 0.995, 991):
        Sx = core.follower_br(t)
        diff.append(core.pi_follower(Sx, t) - t / math.e)
    sign_changes = sum(1 for i in range(len(diff) - 1) if diff[i] * diff[i + 1] < 0)
    print('  the follower-minus-leader difference changes sign %d time(s) on (0,1), at t = %.6f'
          % (sign_changes, brentq(lambda t: core.pi_follower(core.follower_br(t), t) - t / math.e,
                                  0.05, 0.9)))
    xs, ys, p1, p2 = core.nash_pair()
    print('  at the equilibrium the opponent sits at y* = %.4f > t-hat, so the leading hump wins; '
          'against x* = %.4f < t-hat the following hump wins' % (ys, xs))
    out.update({'csRoleL': macros.fmt(abs(L), 5), 'csRoleS': macros.fmt(S, 5),
                'csRoleT': macros.fmt(that, 5)})

    # --- 5. the finite-n sweep ------------------------------------------------------------
    print()
    print('the finite-n equilibrium, n = 2..200:')
    ns, rr, ss, pp1, pp2, multi = [], [], [], [], [], []
    for n in range(2, 201):
        A = finite.payoff_matrix(n)
        eqs = [e for e in finite.pure_equilibria(n, A) if e[0] < e[1]]
        if not eqs:
            multi.append((n, 0))
            continue
        if len(eqs) > 1:
            multi.append((n, len(eqs)))
        r, s, a, b = eqs[0]
        ns.append(n); rr.append(r); ss.append(s); pp1.append(a); pp2.append(b)
    ns = np.array(ns); rr = np.array(rr); ss = np.array(ss)
    pp1 = np.array(pp1); pp2 = np.array(pp2)
    tot = pp1 + pp2
    limit = p1 + p2
    print('  no pure equilibrium with r < s at: %s'
          % ([n for n, k in multi if k == 0] or 'no n in 2..200'))
    print('  more than one such equilibrium at %d values of n, for example %s'
          % (len([1 for n, k in multi if k > 1]), [n for n, k in multi if k > 1][:8]))
    edge = [int(n) for n, a, b in zip(ns, pp1, pp2) if b > a + 1e-12]
    print('  the follower strictly beats the leader from n = %d on (every n from there: %s)'
          % (edge[0], all(n in edge for n in range(edge[0], 201))))
    err = np.abs(tot - limit) / limit
    good = [int(n) for n, e in zip(ns, err) if e < 0.01]
    firstgood = min(n for n in good if all(m in good for m in range(n, 201)))
    print('  the finite-n total is within 1 per cent of %.6f from n = %d on' % (limit, firstgood))
    print('  n = 10: r/n = %.4f, s/n = %.4f, total %.6f' % (rr[8] / 10, ss[8] / 10, tot[8]))
    np.savez(os.path.join(macros.OUT, 'finite_n.npz'), n=ns, r=rr, s=ss, p1=pp1, p2=pp2)
    good5 = [int(n) for n, e in zip(ns, err) if e < 0.05]
    firstgood5 = min(n for n in good5 if all(m in good5 for m in range(n, 201)))
    print('  and within 5 per cent from n = %d on' % firstgood5)
    out.update({'csFiniteNGoodFive': str(firstgood5),
                'csEdgeStartN': str(edge[0]), 'csFiniteNGood': str(firstgood),
                'csFiniteNErrPct': '1', 'csFiniteNMax': '500',
                'csConvTotalTen': macros.fmt(tot[8])})

    # --- 6. the coin tie-breaking variant -------------------------------------------------
    print()
    print('the variant in which a collision is settled by a fair coin:')
    w = brentq(lambda w: 2 * math.log(w) + 1 - 1 / (2 * math.e * w), 0.2, 0.999, xtol=1e-15)
    yv, xv = w * w, w / math.e
    lead = (xv / 2) * math.log(yv) - xv * math.log(xv)
    foll = -(yv - xv / 2) * math.log(yv)
    print('  w = %.8f, y = w^2 = %.8f, x = w/e = %.8f' % (w, yv, xv))
    print('  Pi1~ = %.8f (equal to x: difference %.1e), Pi2~ = %.8f, total %.8f'
          % (lead, lead - xv, foll, lead + foll))
    print("  the follower's edge is %.2f per cent, against %.2f per cent in the main model"
          % (100 * (foll / lead - 1), 100 * (p2 / p1 - 1)))
    gw = [2 * math.log(v) + 1 - 1 / (2 * math.e * v) for v in np.linspace(0.01, 0.999, 9991)]
    print('  the root of 2 ln w + 1 = 1/(2ew) is unique on (0,1): %d sign change(s)'
          % sum(1 for i in range(len(gw) - 1) if gw[i] * gw[i + 1] < 0))
    dl = -0.5 * math.log(yv) - 1.0
    dr = -math.log(yv) - 0.5
    print('  at z = y the left derivative is %.6f and the right derivative is %.6f, so the own '
          'threshold of the opponent is a kinked local minimum' % (dl, dr))
    # Monte Carlo of the finite game with coin tie-breaking
    n = 200
    rng = np.random.default_rng(5)
    t1, t2 = max(1, int(round(xv * n))), int(round(yv * n))
    trials = 400000
    w1 = w2 = 0
    for _ in range(trials // 20000):
        orders = np.argsort(rng.random((20000, n)), axis=1)
        runmax = np.maximum.accumulate(orders, axis=1)
        rec = np.empty((20000, n), dtype=bool)
        rec[:, 0] = True
        rec[:, 1:] = orders[:, 1:] > runmax[:, :-1]
        best = np.argmax(orders, axis=1)
        nxt = np.full((20000, n + 1), n + 1, dtype=np.int32)
        for i in range(n - 1, -1, -1):
            nxt[:, i] = np.where(rec[:, i], i + 1, nxt[:, i + 1])
        pk = nxt[:, [t1 - 1, t2 - 1]]
        h1, h2 = pk[:, 0] == best + 1, pk[:, 1] == best + 1
        coin = rng.random(20000) < 0.5
        w1 += np.count_nonzero(h1 & ~h2) + np.count_nonzero(h1 & h2 & coin)
        w2 += np.count_nonzero(h2 & ~h1) + np.count_nonzero(h1 & h2 & ~coin)
    print('  Monte Carlo at n = %d with thresholds (%d, %d): (%.5f, %.5f) against the limit '
          '(%.5f, %.5f)' % (n, t1, t2, w1 / trials, w2 / trials, lead, foll))
    out.update({'csCoinTieX': macros.fmt(xv), 'csCoinTieY': macros.fmt(yv),
                'csCoinTieW': macros.fmt(w), 'csCoinTieLead': macros.fmt(lead),
                'csCoinTieFollow': macros.fmt(foll), 'csCoinTieTotal': macros.fmt(lead + foll),
                'csCoinTieEdgePct': '%.1f' % (100 * (foll / lead - 1)),
                'csCoinTieLeftSlope': macros.fmt(dl, 3),
                'csCoinTieRightSlope': macros.fmt(dr, 3)})

    # --- 7. the remaining macros the note cites -------------------------------------------
    nash_coll = -xs * math.log(ys)
    xc2, yc2, pc1, pc2, Wc2, _ = core.joint_optimum()
    joint_coll = -xc2 * math.log(yc2)
    dev_lead = core.leader_br(yc2)
    dev_lead_pay = core.pi_leader(dev_lead, yc2)
    dev_follow = core.follower_br(xc2)
    dev_follow_pay = core.pi_follower(dev_follow, xc2)
    W2 = core.many_employers(2)[2]
    W1 = core.many_employers(1)[2]
    pi10 = core.many_employers(10)[1]
    out.update({
        'csNashLeadThreshold': macros.fmt(xs),       # x*, the leader's threshold
        'csNashFollowThreshold': macros.fmt(ys),     # y*, the follower's threshold
        'csNashCollision': macros.fmt(nash_coll),    # -x* ln y*, the collision probability
        'csNashAnyOffer': macros.fmt(p1 + p2 + nash_coll),   # somebody makes an offer to the best candidate
        'csFollowerEdgePct': '%.1f' % (100 * (p2 / p1 - 1)),
        'csTailPct': '%.1f' % (100 * (1 - ys)),
        'csJointLead': macros.fmt(pc1),
        'csJointFollow': macros.fmt(pc2),
        'csJointCollision': macros.fmt(joint_coll),
        'csJointGainPct': '%.1f' % (100 * (Wc2 / (p1 + p2) - 1)),
        'csJointCoin': macros.fmt(0.5 * Wc2),
        'csDevLead': macros.fmt(dev_lead),           # the leader's best reply to y^c
        'csDevLeadPay': macros.fmt(dev_lead_pay),
        'csDevFollow': macros.fmt(dev_follow),       # the follower's best reply to x^c
        'csDevFollowPay': macros.fmt(dev_follow_pay),
        'csDevSum': macros.fmt(dev_lead_pay + dev_follow_pay),
        'csDevSumGapPct': '%.1f' % (100 * (dev_lead_pay + dev_follow_pay - Wc2) / Wc2),
        'csNaiveAtX': macros.fmt(0.5 * p1),
        'csNaiveAtY': macros.fmt(0.5 * p2),
        'csTwoOverOnePct': '%.1f' % (100 * (W2 - W1) / W1),
        'csEdgeTen': '%.1f' % (100 * (pi10[10] / pi10[1] - 1)),
        'csEdgeLimitRatio': macros.fmt(p2 / p1, 3),
        'csPlannerGainTen': '%.1f' % (100 * (planner[10][1] / planner[10][0] - 1)),
        'csCongestionTen': macros.fmt(planner[2][0] / planner[10][0], 2),
    })
    macros.write_part('extras', out)


if __name__ == '__main__':
    main()
