"""The planner's profile with m employers: the totals and thresholds quoted in the remark on the planner.

A planner chooses 0 = x_0 < x_1 < ... < x_m < x_{m+1} = 1 to maximize

    W(x) = sum_j (x_j - x_{j-1}) ln(x_{j+1} / x_j).

In the ratios rho_j = x_j / x_{j+1} the first-order conditions are

    ln rho_{j+1} - ln rho_j = (1 - rho_{j-1}) - rho_{j-1} (1 - rho_{j-2}),   j = 1, ..., m,

with rho_0 = rho_{-1} = 0 and the end condition rho_{m+1} = 1. Given rho_1, the conditions fix
rho_2, ..., rho_{m+1} one after the other, so the interior critical points are the roots in rho_1
of ln rho_{m+1} = 0 with every rho_j, j <= m, in (0, 1). The script finds every such root on a
fine grid in ln rho_1, keeps the one with the largest total, and checks it against a direct
numerical maximization of W in the logarithms of the thresholds from several starting points, which
does not use the first-order conditions.

Run:  python3 scripts/planner_profile.py
"""
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq, minimize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import core, macros                                    # noqa: E402

M_MAX = 8


def shoot(lr1, m):
    """rho_1..rho_{m+1} from ln rho_1, or None if some rho_j, j <= m, leaves (0, 1)."""
    rho = [0.0, 0.0, math.exp(lr1)]                           # rho_{-1}, rho_0, rho_1
    lr = lr1
    for _ in range(m):
        r1, r2 = rho[-2], rho[-3]                             # rho_{j-1}, rho_{j-2}
        lr = lr + (1.0 - r1) - r1 * (1.0 - r2)
        if lr > 50.0:
            return None, lr
        rho.append(math.exp(lr))
    return rho[2:], lr                                        # rho_1..rho_{m+1}, ln rho_{m+1}


def total_from_rho(rho, m):
    x = [0.0] * (m + 2)
    x[m + 1] = 1.0
    for j in range(m, 0, -1):
        x[j] = rho[j - 1] * x[j + 1]
    W = sum((x[j] - x[j - 1]) * math.log(x[j + 1] / x[j]) for j in range(1, m + 1))
    return W, x


def planner_by_shooting(m):
    grid = np.linspace(-60.0, -1e-9, 60001)
    vals = []
    for g in grid:
        rho, lr = shoot(g, m)
        vals.append(lr if rho is not None or lr > 50.0 else np.nan)
    best = None
    for i in range(len(grid) - 1):
        a, b = vals[i], vals[i + 1]
        if not (np.isfinite(a) and np.isfinite(b)) or a * b > 0.0:
            continue
        r = brentq(lambda g: shoot(g, m)[1], grid[i], grid[i + 1], xtol=1e-15, rtol=1e-15)
        rho, _ = shoot(r, m)
        if rho is None or any(not (0.0 < v < 1.0) for v in rho[:m]):
            continue
        W, x = total_from_rho(rho, m)
        if best is None or W > best[0]:
            best = (W, x)
    return best


def planner_by_search(m, seed=0):
    """Direct maximization of W over the logs of the gaps, without the first-order conditions."""
    rng = np.random.default_rng(seed)

    def negW(v):
        with np.errstate(over='ignore'):
            x = np.concatenate(([0.0], np.sort(np.exp(v)), [1.0]))
        if np.any(np.diff(x) <= 0.0) or x[-2] >= 1.0:
            return 1e3
        return -float(np.sum((x[1:-1] - x[:-2]) * np.log(x[2:] / x[1:-1])))

    best = None
    for trial in range(30):
        start = np.sort(np.exp(-rng.uniform(0.3, 20.0, size=m)))
        start[-1] = rng.uniform(0.45, 0.65)
        res = minimize(negW, np.log(start), method='Nelder-Mead',
                       options={'xatol': 1e-12, 'fatol': 1e-15, 'maxiter': 60000,
                                'maxfev': 60000})
        res = minimize(negW, res.x, method='BFGS', options={'gtol': 1e-12})
        if best is None or res.fun < best:
            best = res.fun
    return -best


def main():
    totals, thresholds = {}, {}
    print('   m   planner total (FOC)   direct search          difference   smallest thresholds')
    for m in range(1, M_MAX + 1):
        W, x = planner_by_shooting(m)
        totals[m], thresholds[m] = W, x
        if m <= 6:
            Ws = planner_by_search(m)
            diff = W - Ws
            if diff < -1e-9:
                raise SystemExit('the direct search beats the first-order conditions at m = %d' % m)
            shown = '%.10f' % Ws
        else:
            diff, shown = float('nan'), '(not run)   '
        print('  %2d   %.10f          %s           %.1e      %s'
              % (m, W, shown, diff, ' '.join('%.2e' % v for v in x[1:min(m, 3) + 1])))
    # checks against the closed forms of the paper
    if abs(totals[1] - 1.0 / math.e) > 1e-12:
        raise SystemExit('m = 1 does not return 1/e')
    Wj = core.joint_optimum()[4]                            # the jointly optimal total
    if abs(totals[2] - Wj) > 1e-10:
        raise SystemExit('m = 2 disagrees with the jointly optimal pair: %.12f vs %.12f'
                         % (totals[2], Wj))
    for m in range(2, M_MAX + 1):
        if totals[m] <= totals[m - 1]:
            raise SystemExit('the planner total does not rise at m = %d' % m)
    limit = totals[M_MAX]
    settled = totals[M_MAX] - totals[M_MAX - 1]
    print('total at m = %d: %.9f, change from m = %d: %.1e' % (M_MAX, limit, M_MAX - 1, settled))
    if settled > 5e-9:
        raise SystemExit('the planner total has not settled to seven decimals by m = %d' % M_MAX)
    tail = limit - totals[4]
    print('the fifth and later employers add %.2e in all' % tail)
    print('thresholds at m = 6: %s' % ' '.join('%.3e' % v for v in thresholds[6][1:7]))
    words = {1: 'One', 2: 'Two', 3: 'Three', 4: 'Four', 5: 'Five'}
    out = {'csPlannerTotal' + words[m]: macros.fmt(totals[m], 5) for m in range(1, 6)}
    out['csPlannerLimit'] = macros.fmt(limit, 7)
    out['csPlannerLimitM'] = str(M_MAX)
    # at m = 6 the two employers beyond the fourth hold the two smallest thresholds; they are
    # typeset with \sci, so they are written in e-notation
    out['csPlannerFifth'] = '%.1e' % thresholds[6][2]
    out['csPlannerSixth'] = '%.1e' % thresholds[6][1]
    out['csPlannerTailGain'] = '%.1e' % tail
    macros.write_history_many('planner_profile', out)


if __name__ == '__main__':
    main()
