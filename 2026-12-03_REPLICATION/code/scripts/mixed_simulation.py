"""An independent check of the symmetric mixed equilibrium: play it out.

The shooting problem and the discretized bimatrix game both work from the payoff formula. This
script works from the rules themselves: two employers each draw a threshold from the equilibrium
distribution F, the candidates arrive in a random order, each employer stops at the first relative
best at or after his threshold, and a win is recorded only when exactly one of them names the
overall best. If the construction is right, each employer wins about a = 0.1219 of the time, and an
employer who departs from F does no better.

Run (after mixed_equilibrium.py):  python3 scripts/mixed_simulation.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import macros, mixed                                  # noqa: E402


def picks_for(orders, thresholds):
    """The 1-based position each row's threshold stops at; n+1 means it never stops."""
    b, n = orders.shape
    runmax = np.maximum.accumulate(orders, axis=1)
    rec = np.empty((b, n), dtype=bool)
    rec[:, 0] = True
    rec[:, 1:] = orders[:, 1:] > runmax[:, :-1]
    nxt = np.full((b, n + 1), n + 1, dtype=np.int32)
    for i in range(n - 1, -1, -1):
        nxt[:, i] = np.where(rec[:, i], i + 1, nxt[:, i + 1])
    return nxt[np.arange(b), thresholds - 1], np.argmax(orders, axis=1) + 1


def main():
    res = mixed.solve()
    a, b = res['a'], res['b']
    z, F = res['z'], res['F']
    rng = np.random.default_rng(31415)
    n = 500
    trials = 400000
    batch = 20000

    def draw(k):
        u = rng.random(k)
        return np.interp(u, F, z)

    w1 = w2 = 0
    for _ in range(trials // batch):
        orders = np.argsort(rng.random((batch, n)), axis=1)
        t1 = np.maximum(1, np.round(draw(batch) * n).astype(int))
        t2 = np.maximum(1, np.round(draw(batch) * n).astype(int))
        p1, best = picks_for(orders, t1)
        p2, _ = picks_for(orders, t2)
        h1, h2 = p1 == best, p2 == best
        w1 += np.count_nonzero(h1 & ~h2)
        w2 += np.count_nonzero(h2 & ~h1)
    se = np.sqrt(a * (1 - a) / trials)
    print('both employers drawing from F, n = %d, %d orders:' % (n, trials))
    print('  simulated %.5f and %.5f against a = %.5f (one standard error is %.5f)'
          % (w1 / trials, w2 / trials, a, se))
    print('  the two are within %.1f standard errors of a' % max(abs(w1 / trials - a) / se,
                                                                 abs(w2 / trials - a) / se))

    print()
    print('one employer deviating to a fixed threshold, the other drawing from F:')
    print('      z     simulated   Pi(z | F)   on the support?')
    for zdev in (0.05, 0.10, 0.20, 0.40, 0.60, 0.75, 0.90):
        wins = 0
        for _ in range(trials // batch // 4):
            orders = np.argsort(rng.random((batch, n)), axis=1)
            td = np.full(batch, max(1, int(round(zdev * n))))
            tf = np.maximum(1, np.round(draw(batch) * n).astype(int))
            pd, best = picks_for(orders, td)
            pf, _ = picks_for(orders, tf)
            wins += np.count_nonzero((pd == best) & (pf != best))
        m = trials // batch // 4 * batch
        print('  %.4f    %.5f     %.5f     %s'
              % (zdev, wins / m, mixed.pi_against(zdev, res),
                 'yes' if a <= zdev <= b else 'no'))

    macros.write_part('mixed_sim', {
        'csMixedSimOne': macros.fmt(w1 / trials),
        'csMixedSimTwo': macros.fmt(w2 / trials),
        'csMixedSimN': '500',
    })


if __name__ == '__main__':
    main()
