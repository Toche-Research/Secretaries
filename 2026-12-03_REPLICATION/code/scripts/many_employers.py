"""Task 4: m employers.

Checks, in order: the payoff formula Pi_j = (x_j - x_{j-1}) ln(x_{j+1}/x_j) by simulation on finite
n for m = 2, 3, 4; the first-order condition, by maximizing Pi_j over x_j against the neighbours
the recursion produces; that rho_j = exp(rho_{j-1} - 1) with rho_0 = 0 reproduces the m = 1 and
m = 2 answers; the totals and their non-monotonicity; and the asymptotics x_j ~ (j/m)^2,
Pi_j ~ 4/m^2, W_m ~ 4/m, with fitted constants and the rate at which they are approached.

Run:  python3 scripts/many_employers.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import core, macros                                   # noqa: E402


def main():
    out = {}
    rng = np.random.default_rng(991)

    # --- the recursion against the known cases ---------------------------------------------
    x1, pi1, W1, rho1 = core.many_employers(1)
    x2, pi2, W2, rho2 = core.many_employers(2)
    xs, ys, p1, p2 = core.nash_pair()
    print('the recursion rho_j = exp(rho_{j-1} - 1), rho_0 = 0:')
    print('  m = 1: rho_1 = %.10f (1/e = %.10f), x_1 = %.10f, Pi_1 = %.10f (1/e)'
          % (rho1[1], 1 / math.e, x1[1], pi1[1]))
    print('  m = 2: x_1 = %.10f (x* = %.10f, difference %.1e), x_2 = %.10f (y* = %.10f, %.1e)'
          % (x2[1], xs, x2[1] - xs, x2[2], ys, x2[2] - ys))
    print('         Pi_1 = %.10f (%.1e), Pi_2 = %.10f (%.1e)'
          % (pi2[1], pi2[1] - p1, pi2[2], pi2[2] - p2))

    # the two ways of writing Pi_j must agree
    worst = 0.0
    for m in (1, 2, 3, 4, 7, 20, 100):
        x, pi, W, rho = core.many_employers(m)
        for j in range(1, m + 1):
            worst = max(worst, abs(pi[j] - core.many_payoff_direct(x, j)))
    print('  Pi_j = x_j (1 - rho_{j-1})^2 against (x_j - x_{j-1}) ln(x_{j+1}/x_j): worst %.1e'
          % worst)
    out['csManyPayoffFormsGap'] = '%.0e' % max(worst, 1e-99)

    # --- the first-order condition ----------------------------------------------------------
    print()
    print('the first-order condition, by maximizing Pi_j over x_j with the neighbours fixed:')
    worst = 0.0
    for m in (2, 3, 4, 8):
        x, pi, W, rho = core.many_employers(m)
        for j in range(1, m + 1):
            zs = np.linspace(x[j - 1] + 1e-9, x[j + 1] - 1e-9, 400001)
            vals = (zs - x[j - 1]) * np.log(x[j + 1] / zs)
            zb = zs[int(np.argmax(vals))]
            worst = max(worst, abs(zb - x[j]))
    print('  worst |argmax - x_j| over m = 2, 3, 4, 8 and all j: %.1e' % worst)
    out['csManyFocError'] = '%.0e' % worst

    # --- simulation on finite n -------------------------------------------------------------
    print()
    print('simulation of the m-employer game on finite n (the thresholds rounded to the grid, and')
    print('the formula evaluated at the rounded thresholds, so that only the formula is on trial):')
    for m in (2, 3, 4):
        xc, pic, Wc, rho = core.many_employers(m)
        for n in (200, 500):
            t = [max(1, int(round(xc[j] * n))) for j in range(1, m + 1)]
            if len(set(t)) < m:
                continue
            xr = [0.0] + [tt / n for tt in t] + [1.0]
            pred = [core.many_payoff_direct(xr, j) for j in range(1, m + 1)]
            sim = core.simulate_many(n, t, 400000, rng)
            print('  m = %d, n = %3d, thresholds %s:' % (m, n, t))
            print('     simulated %s' % ' '.join('%.5f' % v for v in sim))
            print('     formula   %s   worst gap %.5f'
                  % (' '.join('%.5f' % v for v in pred),
                     max(abs(a - b) for a, b in zip(sim, pred))))
            out['csManySimGap'] = macros.fmt(max(abs(a - b) for a, b in zip(sim, pred)), 4)

    # --- the totals --------------------------------------------------------------------------
    print()
    print('equilibrium thresholds, payoffs and totals:')
    totals = {}
    for m in range(1, 11):
        x, pi, W, rho = core.many_employers(m)
        totals[m] = W
        print('  m = %2d: W = %.6f   thresholds %s' % (m, W, ' '.join('%.4f' % x[j]
                                                                      for j in range(1, m + 1))))
        print('          payoffs    %s' % ' '.join('%.4f' % pi[j] for j in range(1, m + 1)))
    order = sorted(totals, key=lambda k: -totals[k])
    print('  totals ranked: %s' % ', '.join('W_%d = %.4f' % (k, totals[k]) for k in order))
    peak = order[0]
    print('  the total peaks at m = %d' % peak)
    print('  W_2 > W_3 > W_1 > W_4: %s' % (totals[2] > totals[3] > totals[1] > totals[4]))
    print('  W_2 > W_1 > W_3 as DESIGN section 9 words it: %s'
          % (totals[2] > totals[1] > totals[3]))
    big = [m for m in range(1, 60) if core.many_employers(m)[2] > totals[1]]
    print('  m for which W_m beats the single employer 1/e: %s' % big)

    # --- the asymptotics ---------------------------------------------------------------------
    print()
    print('asymptotics. eps_j = 1 - rho_j satisfies eps_j = 1 - exp(-eps_{j-1}), and j eps_j -> 2:')
    rho = core.rho_sequence(4000)
    for j in (1, 2, 5, 10, 50, 100, 500, 1000, 4000):
        eps = 1 - rho[j]
        print('    j = %4d: eps_j = %.8f, j eps_j = %.6f, j(j eps_j - 2)/ln j = %.4f'
              % (j, eps, j * eps, (j * eps - 2) * j / math.log(j) if j > 1 else float('nan')))

    print()
    print('x_j against (j/m)^2 and Pi_j against 4/m^2:')
    print('     m     j   x_j        (j/m)^2    ratio     m^2 Pi_j   m^2 Pi_j/4')
    for m in (20, 100, 500):
        x, pi, W, rho = core.many_employers(m)
        for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
            j = max(1, int(round(frac * m)))
            print('  %5d %5d   %.6f   %.6f   %.5f   %.6f   %.5f'
                  % (m, j, x[j], (j / m) ** 2, x[j] / (j / m) ** 2, m * m * pi[j],
                     m * m * pi[j] / 4))

    print()
    print('the total: m W_m against 4:')
    rows = []
    for m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096):
        x, pi, W, rho = core.many_employers(m)
        rows.append((m, W, m * W))
        print('  m = %5d: W_m = %.8f, m W_m = %.6f, (m W_m - 4) m/ln m = %.4f'
              % (m, W, m * W, (m * W - 4) * m / math.log(m) if m > 1 else float('nan')))
    # fit m W_m = 4 + c ln m / m over the larger m, which is the shape the eps_j correction gives
    ms = np.array([r[0] for r in rows if r[0] >= 64], dtype=float)
    ys_ = np.array([r[2] for r in rows if r[0] >= 64])
    c = float(np.polyfit(np.log(ms) / ms, ys_, 1)[0])
    const = float(np.polyfit(np.log(ms) / ms, ys_, 1)[1])
    print('  least squares on m W_m = C + c ln m / m for m >= 64: C = %.5f, c = %.4f'
          % (const, c))
    print('  so W_m = 4/m + O(ln m / m^2): the limit is 4 and the approach is slow, '
          'the relative error at m = 4096 still being %.3f per cent'
          % (100 * abs(rows[-1][2] - 4) / 4))

    x100, pi100, W100, _ = core.many_employers(100)
    out.update({
        'csWone': macros.fmt(totals[1]),         # the single employer's 1/e
        'csWtwo': macros.fmt(totals[2]),         # two employers between them
        'csWthree': macros.fmt(totals[3]),
        'csWfour': macros.fmt(totals[4]),
        'csWfive': macros.fmt(totals[5]),
        'csWten': macros.fmt(totals[10]),
        'csWpeak': str(peak),                    # where the total peaks
        'csManyBeatOne': ', '.join(str(k) for k in big),
        'csJepsLimit': '2',
        'csJeps': macros.fmt(4000 * (1 - rho[4000]), 4),
        'csmWm': macros.fmt(rows[-1][2], 4),     # m W_m at m = 4096
        'csmWmErrorPct': '%.2f' % (100 * abs(rows[-1][2] - 4) / 4),
        'csFitC': macros.fmt(const, 3),
        'csFitc': macros.fmt(c, 2),
        'csMsqPiHalf': macros.fmt(500 ** 2 * core.many_employers(500)[1][250] / 4, 4),
        'csXhundredHalf': macros.fmt(x100[50], 4),
    })
    for m in range(1, 5):
        x, pi, W, rho = core.many_employers(m)
        for j in range(1, m + 1):
            out['csX%dof%d' % (j, m)] = macros.fmt(x[j])
            out['csPi%dof%d' % (j, m)] = macros.fmt(pi[j])
    macros.write_part('many', out)


if __name__ == '__main__':
    main()
