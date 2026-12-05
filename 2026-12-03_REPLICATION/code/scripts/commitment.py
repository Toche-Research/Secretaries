"""The game in which one employer commits publicly to her threshold before the other chooses.

The first mover announces a threshold c that binds her. The second mover observes c and plays a best
reply to it; the first mover chooses c knowing that reply. This is the sequential counterpart of the
simultaneous threshold game of Sections 2 and 3, and the proposition it supports says:

    the first mover commits to c = 1/e, the second mover replies with 1/e^2, and the payoffs are
    1/e - 1/e^2 to the first mover and 1/e^2 to the second, so the total is 1/e.

What is checked here, in the order the proof uses it:

 1. the role-switch threshold t-hat of the simultaneous game lies below 1/e, so against c = 1/e the
    second mover strictly prefers the lower hump;
 2. the first mover's payoff when the reply is the lower hump, (1 - 1/e)(-c ln c), is maximized at
    c = 1/e with value 1/e - 1/e^2;
 3. the first mover's payoff when the reply is the upper hump, L(c) = c ln(S(c)/c) on c < t-hat,
    stays below 1/e - 1/e^2, both through the two-piece bound the proof prints and by direct
    maximization;
 4. the whole outcome by brute force, with the second mover's reply found on a grid and with no use
    of the closed-form best replies, so that 1 to 3 are not checking themselves;
 5. the finite game, from the exact payoff matrix, where the second mover's reply is an argmax over
    all n thresholds and ties are broken against the first mover;
 6. the reason the commitment outcome is not an equilibrium of the simultaneous game: the first
    mover's best reply to 1/e^2 is not 1/e.

Run:  python3 scripts/commitment.py
"""
import math
import os
import sys

import numpy as np
from scipy.optimize import minimize_scalar

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import core, macros                                   # noqa: E402

E = math.e
FAIL = []


def check(name, ok, detail=''):
    print('%-4s %-66s %s' % ('ok' if ok else 'FAIL', name, detail))
    if not ok:
        FAIL.append(name)


def second_reply(c):
    """The second mover's best reply to a commitment c, from the two closed-form humps, and her
    payoff. Returns (z, payoff to second, 'below' or 'above')."""
    lo, lo_pay = core.leader_br(c), c / E
    hi = core.follower_br(c)
    hi_pay = core.pi_follower(hi, c)
    return (lo, lo_pay, 'below') if lo_pay >= hi_pay else (hi, hi_pay, 'above')


def first_payoff(c):
    z, _, side = second_reply(c)
    return core.pi_follower(c, z) if side == 'below' else core.pi_leader(c, z)


def main():
    out = {}
    target = 1 / E - 1 / E ** 2

    # --- 1. t-hat < 1/e ---------------------------------------------------------------------
    L = (1 - math.sqrt(1 + 4 * E)) / (2 * E)            # the negative root of e L^2 - L - 1 = 0
    S_hat = math.exp(L)
    t_hat = S_hat * (1 + L)
    check('the role-switch threshold lies below 1/e', t_hat < 1 / E,
          't-hat = %.6f against 1/e = %.6f' % (t_hat, 1 / E))
    z, pay2, side = second_reply(1 / E)
    above = core.follower_br(1 / E)
    above_pay = core.pi_follower(above, 1 / E)
    check('against c = 1/e the second mover replies below, at 1/e^2', side == 'below'
          and abs(z - E ** -2) < 1e-12,
          'below pays %.6f, above (at %.4f) pays %.6f' % (pay2, above, above_pay))

    # --- 2. the late commitment -------------------------------------------------------------
    r = minimize_scalar(lambda c: (1 - 1 / E) * c * math.log(c), bounds=(t_hat, 1 - 1e-9),
                        method='bounded', options={'xatol': 1e-13})
    check('(1 - 1/e)(-c ln c) is maximized at c = 1/e', abs(r.x - 1 / E) < 1e-6,
          'argmax %.8f, value %.8f against 1/e - 1/e^2 = %.8f' % (r.x, -r.fun, target))

    # --- 3. the early commitment never does as well -----------------------------------------
    def Lc(c):
        return core.pi_leader(c, core.follower_br(c))
    cs = np.linspace(1e-4, t_hat, 200001)
    Lvals = np.array([Lc(c) for c in cs[::40]])
    i = int(Lvals.argmax())
    r3 = minimize_scalar(lambda c: -Lc(c), bounds=(1e-4, t_hat), method='bounded',
                         options={'xatol': 1e-13})
    early_c, early_v = r3.x, -r3.fun
    check('committing early is worse: sup of c ln(S(c)/c) on c < t-hat', early_v < target,
          'max %.6f at c = %.4f (grid %.6f), against %.6f' % (early_v, early_c, Lvals[i], target))
    # the two-piece bound of the proof, in l = 1 + ln S(c), where L(c) = e^(l-1) (-l ln l)
    l_hat = 1 + L
    piece1 = math.exp(0.5 - 1) / E                      # l <= 1/2: e^(l-1) <= e^(-1/2), -l ln l <= 1/e
    piece2 = S_hat * 0.5 * math.log(2)                  # 1/2 <= l <= l-hat: -l ln l <= (ln 2)/2
    check('the printed bound: e^(-3/2) on l <= 1/2', piece1 < target,
          '%.6f < %.6f' % (piece1, target))
    check('the printed bound: S-hat (ln 2)/2 on 1/2 <= l <= l-hat', piece2 < target and l_hat > 0.5
          and l_hat < 1,
          '%.6f < %.6f, with l-hat = %.6f' % (piece2, target, l_hat))
    ident = max(abs(Lc(c) - math.exp((1 + math.log(core.follower_br(c))) - 1)
                    * (-(1 + math.log(core.follower_br(c)))
                       * math.log(1 + math.log(core.follower_br(c)))))
                for c in np.linspace(0.01, t_hat, 400))
    check('the identity L(c) = e^(l-1)(-l ln l) behind that bound', ident < 1e-12,
          'worst gap %.1e' % ident)

    # --- 4. brute force, with no closed-form reply ------------------------------------------
    zs = np.linspace(1e-4, 1 - 1e-4, 9999)
    lz = np.log(zs)

    def brute(c):
        pay = np.where(zs < c, zs * (math.log(c) - lz), -(zs - c) * lz)
        pay[np.abs(zs - c) < 1e-12] = 0.0
        z = zs[int(pay.argmax())]
        return core.payoff(c, z), z
    grid = np.linspace(0.01, 0.99, 981)
    vals = [brute(c) for c in grid]
    k = int(np.argmax([v for v, _ in vals]))
    check('brute force over commitments and replies agrees',
          abs(grid[k] - 1 / E) < 2e-3 and abs(vals[k][0] - target) < 1e-4
          and abs(vals[k][1] - E ** -2) < 2e-3,
          'best c = %.3f, reply %.4f, payoff %.5f' % (grid[k], vals[k][1], vals[k][0]))

    # --- 5. the finite game -------------------------------------------------------------------
    fin = {}
    for n in (100, 1000):
        A = np.array([[core.win_prob_from_closed(n, t, u) for u in range(1, n + 1)]
                      for t in range(1, n + 1)])           # A[t-1, u-1]: payoff to t against u
        best = None
        for c in range(1, n + 1):
            col = A[:, c - 1]                              # the second mover's payoffs against c
            top = col.max()
            replies = np.flatnonzero(col >= top - 1e-15) + 1
            mine = min(A[c - 1, z - 1] for z in replies)   # ties broken against the first mover
            if best is None or mine > best[0] + 1e-15:
                z = min(replies, key=lambda zz: A[c - 1, zz - 1])
                best = (mine, c, int(z), float(col[z - 1]))
        fin[n] = best
        print('     n = %4d: commit at %d (n/e = %.1f), reply %d (n/e^2 = %.1f), payoffs %.4f and %.4f'
              % (n, best[1], n / E, best[2], n / E ** 2, best[0], best[3]))
    check('at n = 1000 the commitment is within one position of n/e and pays within 1e-3',
          abs(fin[1000][1] - 1000 / E) <= 1.5 and abs(fin[1000][0] - target) < 1e-3
          and abs(fin[1000][2] - 1000 / E ** 2) <= 1.5)

    # --- 6. why this is not an equilibrium of the simultaneous game ---------------------------
    back = core.follower_br(E ** -2)
    back_pay = core.pi_follower(back, E ** -2)
    check('against 1/e^2 the best threshold is not 1/e', back_pay > target + 1e-3,
          'best reply %.4f pays %.4f against %.4f at 1/e' % (back, back_pay, target))

    x, y, p1, p2 = core.nash_pair()
    out.update({
        'csStkSwitch': macros.fmt(t_hat),
        'csStkFirst': macros.fmt(1 / E),
        'csStkSecond': macros.fmt(E ** -2),
        'csStkFirstPay': macros.fmt(target),
        'csStkSecondPay': macros.fmt(E ** -2),
        'csStkTotal': macros.fmt(1 / E),
        'csStkCollision': macros.fmt(-E ** -2 * math.log(1 / E)),
        'csStkEdgePct': '%.0f' % (100 * (target / E ** -2 - 1)),
        'csStkFirstOverFollowPct': '%.1f' % (100 * (target / p2 - 1)),
        'csStkSecondBelowLeadPct': '%.1f' % (100 * (1 - E ** -2 / p1)),
        'csStkTotalBelowNashPct': '%.1f' % (100 * (1 - (1 / E) / (p1 + p2))),
        'csStkSecondAbove': macros.fmt(above),
        'csStkSecondAbovePay': macros.fmt(above_pay),
        'csStkEarly': macros.fmt(early_c),
        'csStkEarlyPay': macros.fmt(early_v),
        'csStkBoundOne': macros.fmt(piece1),
        'csStkBoundTwo': macros.fmt(piece2),
        'csStkBack': macros.fmt(back),
        'csStkBackPay': macros.fmt(back_pay),
        'csStkEllHat': macros.fmt(l_hat),
        'csStkFinNOverE': '%.1f' % (1000 / E),
        'csStkFinNOverEE': '%.1f' % (1000 / E ** 2),
        'csStkFinN': '%d' % 1000,
        'csStkFinFirst': '%d' % fin[1000][1],
        'csStkFinSecond': '%d' % fin[1000][2],
        'csStkFinFirstPay': macros.fmt(fin[1000][0]),
        'csStkFinSecondPay': macros.fmt(fin[1000][3]),
    })
    macros.write_part('commitment', out)
    if FAIL:
        print('\n%d CHECK(S) FAILED: %s' % (len(FAIL), ', '.join(FAIL)))
        sys.exit(1)
    print('\nall checks passed')


if __name__ == '__main__':
    main()
