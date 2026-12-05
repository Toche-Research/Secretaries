"""Task 3: the symmetric mixed equilibrium.

The equilibrium is constructed by the shooting problem of secretaries/mixed.py, which is exact up
to the ODE solve, and the answer is then cross-checked against a symmetric equilibrium of the
discretized bimatrix game found by replicator dynamics and by fictitious play from several starts.

Run:  python3 scripts/mixed_equilibrium.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import core, macros, mixed                            # noqa: E402


def main():
    out = {}
    res = mixed.solve()
    a, b = res['a'], res['b']
    print('the shooting solution:')
    print('  a = %.10f   b = %.10f   residual of A(a) = 1: %.3e' % (a, b, res['residual']))
    print('  grid refinement: a with 2e5 points %.10f, with 1e6 points %.10f'
          % (a, mixed.solve(n=1000001)['a']))

    # --- the three consistency checks the shooting does not impose -------------------------
    Bb = float(res['sol'].sol(b)[1])
    print()
    print('consistency checks:')
    print('  1. B(b) = -b ln b: computed %.10f, required %.10f, residual %.3e'
          % (Bb, -b * math.log(b), Bb + b * math.log(b)))
    zs, pis = mixed.pi_on_support(res)
    print('  2. Pi constant on the support: mean %.10f, max |Pi - a| = %.3e'
          % (pis.mean(), np.max(np.abs(pis - a))))
    print('     Pi(a) = a by construction: a = %.10f' % a)
    print('  3. Pi(b) = b (ln b)^2 = %.10f, a - b(ln b)^2 = %.3e'
          % (b * math.log(b) ** 2, a - b * math.log(b) ** 2))

    # --- off the support -------------------------------------------------------------------
    zl = np.linspace(1e-4, a, 2001)
    zr = np.linspace(b, 0.9999, 2001)
    pl, pr = mixed.pi_off_support(res, zl), mixed.pi_off_support(res, zr)
    print()
    print('off the support, in closed form:')
    print('  below a: Pi(z) = z(1 + ln(a/z)), rising to a; max %.10f at z = %.6f'
          % (pl.max(), zl[int(np.argmax(pl))]))
    print('  above b: Pi(z) = -ln z (z - b - b ln b); max %.10f at z = %.6f'
          % (pr.max(), zr[int(np.argmax(pr))]))
    print('  largest payoff anywhere off the support minus a: %.3e'
          % (max(pl.max(), pr.max()) - a))
    # a few explicit deviations
    for z in (0.02, 0.05, 0.1, 0.3, 0.5, 0.7, 0.8, 0.9):
        print('    Pi(%.2f) = %.6f%s' % (z, mixed.pi_against(z, res),
                                         '' if a <= z <= b else '   (off the support)'))

    # --- the shape of F --------------------------------------------------------------------
    print()
    print('the equilibrium distribution:')
    print('  support [%.6f, %.6f], an interval strictly inside (0,1); no atom anywhere, since F '
          'is the solution of an ODE with F(a) = 0 and F(b) = 1' % (a, b))
    fa = 1.0 / (a * (1.0 - math.log(a)))
    fb = (2.0 + math.log(b)) / (b * (1.0 - math.log(b)))
    print('  density at the endpoints: f(a) = %.6f, f(b) = %.6f; both finite, so f blows up at '
          'neither end' % (fa, fb))
    print('  f from the ODE at a: %.6f, at b: %.6f (check)' % (res['f'][0], res['f'][-1]))
    print('  f is positive throughout: min %.6f, max %.6f' % (res['f'].min(), res['f'].max()))
    deciles = []
    for q in np.arange(0.1, 1.0, 0.1):
        i = int(np.searchsorted(res['F'], q))
        deciles.append(res['z'][min(i, len(res['z']) - 1)])
        print('    F(z) = %.1f at z = %.6f' % (q, deciles[-1]))
    mean = b + b * math.log(b)
    mean_num = float(np.trapezoid(res['z'] * res['f'], res['z']))
    print('  mean threshold b(1 + ln b) = %.6f (numerically %.6f)' % (mean, mean_num))
    print('  median %.6f, the pure-equilibrium thresholds x* = %.6f and y* = %.6f for comparison'
          % (deciles[4], *core.nash_pair()[:2]))

    # --- what it is worth ------------------------------------------------------------------
    xs, ys, p1, p2 = core.nash_pair()
    nash_total = p1 + p2
    coin = 0.5 * nash_total
    print()
    print('the value of the game:')
    print('  symmetric mixed equilibrium: %.6f each, %.6f between them' % (a, 2 * a))
    print('  public coin over the pure equilibria: %.6f each, %.6f between them'
          % (coin, nash_total))
    print('  the naive two-point mix (half the mass on x*, half on y*): %.6f to play y*, %.6f to '
          'play x*, average %.6f' % (0.5 * p2, 0.5 * p1, 0.25 * nash_total))
    print('  ratio of the mixed total to the asymmetric Nash total: %.4f' % (2 * a / nash_total))
    print('  the mixed equilibrium pays %.2f per cent more than the naive mixture it is often '
          'confused with' % (100 * (a / (0.25 * nash_total) - 1)))

    # --- the bimatrix cross-check ----------------------------------------------------------
    print()
    for K in (200, 400, 800):
        xs_grid = (np.arange(K) + 0.5) / K
        A = core.grid_matrix(xs_grid)
        p = core.lemke_howson_symmetric(A, tries=6, seed=11, steps=120000, dt=0.03)
        v, gain, spread, supp, u = core.eq_check(A, p, tol=1e-7)
        pf = core.fictitious_play(A, np.ones(K), steps=60000)
        vf, gainf, _, suppf, _ = core.eq_check(A, pf, tol=1e-7)
        lo = xs_grid[supp].min() if len(supp) else float('nan')
        hi = xs_grid[supp].max() if len(supp) else float('nan')
        # the discretized distribution against the shooting one, as a sup-norm on the c.d.f.
        cum = np.cumsum(p)
        dev = np.max(np.abs(cum - mixed.cdf(res, xs_grid + 0.5 / K)))
        print('bimatrix grid K = %4d: replicator value %.6f (a = %.6f), max gain from deviating '
              '%.2e, payoff spread on the support %.2e, support [%.4f, %.4f], sup|F_K - F| = %.4f'
              % (K, v, a, gain, spread, lo, hi, dev))
        print('                        fictitious play value %.6f, max gain %.2e, support size %d'
              % (vf, gainf, len(suppf)))
        if K == 400:
            out['csGridK'] = str(K)
            out['csGridValue'] = macros.fmt(v)
            out['csGridGain'] = '%.0e' % max(gain, 1e-99)
            out['csGridSupDev'] = macros.fmt(dev, 3)

    # Proposition prop:mixedunique: F(z) = int_t^alpha (1 + s - e^{s-alpha}) / s^2 ds in the
    # variable t = 1 - ln z, and the density f(z) = (1 + t - e^{t-alpha}) / (t^2 z). Both are
    # compared with the shooting solution, and the density is minimized inside the support.
    alpha, beta = 1.0 - math.log(a), 1.0 - math.log(b)

    def _closed_cdf(zz):
        tt = 1.0 - np.log(zz)
        vals = np.empty_like(tt)
        for i, ti in enumerate(tt):
            steps = 4000
            h = (alpha - ti) / steps
            s_grid = ti + h * np.arange(steps + 1)
            integrand = (1.0 + s_grid - np.exp(s_grid - alpha)) / s_grid ** 2
            w = np.ones(steps + 1)
            w[1:-1:2], w[2:-1:2] = 4.0, 2.0
            vals[i] = h / 3.0 * np.sum(w * integrand)
        return vals

    def _closed_pdf(zz):
        tt = 1.0 - np.log(zz)
        return (1.0 + tt - np.exp(tt - alpha)) / (tt ** 2 * zz)

    inside = (res['z'] >= a) & (res['z'] <= b)
    closed_gap = float(np.max(np.abs(_closed_cdf(res['z'][inside]) - res['F'][inside])))
    dens = _closed_pdf(res['z'][inside])
    jmin = int(np.argmin(dens))
    fmin, zmin = float(dens[jmin]), float(res['z'][inside][jmin])
    print('closed form against the shooting solution: sup|F - F_closed| = %.1e, density minimized '
          'at z = %.6f with f = %.6f, against f(a) = %.6f and f(b) = %.6f'
          % (closed_gap, zmin, fmin, fa, fb))

    out.update({
        'csMixedA': macros.fmt(a),               # the lower endpoint of the support, and the value
        'csMixedASix': macros.fmt(a, 6),
        'csMixedB': macros.fmt(b),               # the upper endpoint of the support
        'csMixedBSix': macros.fmt(b, 6),
        # the roots in the variable t = 1 - ln z, the coordinates of the closed-form solution
        'csMixedAlpha': macros.fmt(1.0 - math.log(a), 6),
        'csMixedBeta': macros.fmt(1.0 - math.log(b), 6),
        # the closed form of Proposition prop:mixedunique against the shooting solution
        'csMixedClosedGap': '%.0e' % closed_gap,
        'csMixedDensityMin': macros.fmt(fmin, 3),
        'csMixedDensityArgMin': macros.fmt(zmin, 4),
        'csMixedTotal': macros.fmt(2 * a),       # the two employers' total under the mixture
        'csMixedRatio': macros.fmt(2 * a / nash_total, 3),   # that total over the Nash total
        'csMixedMean': macros.fmt(mean),         # the mean threshold b(1 + ln b)
        'csMixedMedian': macros.fmt(deciles[4]),
        'csMixedDensityA': macros.fmt(fa, 3),
        'csMixedDensityB': macros.fmt(fb, 3),
        'csMixedFlatDev': '%.0e' % np.max(np.abs(pis - a)),
        'csMixedOffMax': macros.fmt(max(pl.max(), pr.max())),
        'csMixedResidualB': '%.0e' % abs(Bb + b * math.log(b)),
        'csMixedResidualPi': '%.0e' % abs(a - b * math.log(b) ** 2),
        'csNaivePerPlayer': macros.fmt(0.25 * nash_total),
        'csMixedOverNaive': '%.1f' % (100 * (a / (0.25 * nash_total) - 1)),
    })
    macros.write_part('mixed', out)
    np.savez(os.path.join(macros.OUT, 'mixed_solution.npz'), z=res['z'], F=res['F'], f=res['f'],
             a=a, b=b, pi_z=zs, pi=pis)


if __name__ == '__main__':
    main()
