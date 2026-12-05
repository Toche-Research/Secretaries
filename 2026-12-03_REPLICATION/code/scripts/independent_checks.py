"""Independent checks of the closed forms, of the equilibrium rules and of the numbers typed in the text.

Nothing here imports the package `secretaries`: every quantity is recomputed from the definitions
of the paper, so that this file checks the paper and the other scripts at once.

  check_closed_forms          the constants of the unrestricted game and the identities used in the
                              proof of the bounds on the total (K(b) = 2b and the rest)
  check_family_rules          the stationary family: a rule for Employer 2 that is not a best reply
                              against the rule of the paper, exactly at finite n, with
                              both employers' best-reply values by backward induction
  check_smallest_total        the smallest equilibrium total: a dynamic programme at finite n
  check_coin_humps            coin tie-breaking: each threshold is a best reply over both humps
  check_many_best_replies     m employers: no employer gains by moving her threshold anywhere
  check_marks                 the numbers marked as exact or as approximate
  check_hand_typed            numbers typed by hand in the text
  write_macros                the macros of these checks, to out/macros/numbers_checks.tex

Run:  python3 scripts/independent_checks.py          (about two minutes)
"""
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq, minimize

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MACRO_OUT = os.path.join(HERE, 'out', 'macros', 'numbers_checks.tex')

E = math.e
A = math.exp(-1.5)                                   # e^{-3/2}
XI0 = brentq(lambda v: math.exp(v - 1) + v - 2.5, 1.0, 1.5, xtol=1e-15)
B = math.exp(-XI0)                                   # e^{-xi_0}
L0 = 1 - math.sqrt(1 - 2 * (XI0 - 1))
C0 = math.exp(-L0)
YS = math.exp(1 / E - 1)                             # y*
XS = YS / E                                          # x*


def J(u):
    """Value of the classical problem run alone from the date u."""
    return 1 / E if u <= 1 / E else -u * math.log(u)


def K(d):
    """Total when the first offer goes to the first candidate at or after d <= 1/e."""
    return 1 / E - d * math.log(d) - d / 2


# ---------------------------------------------------------------------------------------------
def check_closed_forms():
    print('== closed forms ==')
    print('xi_0 = %.10f   e^-xi_0 = %.10f   2e^-xi_0 = %.10f' % (XI0, B, 2 * B))
    print('L_0  = %.10f   c_0     = %.10f' % (L0, C0))
    print('e^-3/2 = %.10f  1/e = %.10f  e^-3/2 + 1/e = %.10f  3/(2e) = %.10f'
          % (A, 1 / E, A + 1 / E, 1.5 / E))
    # K by numerical integration against the closed form
    from scipy.integrate import quad
    for d in (A, 0.25, B, 0.33, 1 / E):
        i1 = quad(lambda w: d / w ** 2 * (w + 1 / E), d, 1 / E)[0]
        i2 = quad(lambda w: d / w ** 2 * w * (1 - math.log(w)), 1 / E, 1)[0]
        assert abs(i1 + i2 - K(d)) < 1e-10, (d, i1 + i2, K(d))
    assert abs(K(A) - (A + 1 / E)) < 1e-14
    assert abs(K(1 / E) - 1.5 / E) < 1e-14
    assert abs(K(B) - 2 * B) < 1e-12                 # equation (xizero) says 1/e = b(5/2 - xi_0)
    # K rises to e^{-3/2} and falls after it
    grid = np.linspace(0.01, 1 / E, 4001)
    kk = np.array([K(d) for d in grid])
    assert abs(grid[kk.argmax()] - A) < 1e-3
    # h(u) = 1/e - u ln u - 5u/2 decreases on [e^{-3/2}, 1/e) and vanishes at b only
    h = lambda u: 1 / E - u * math.log(u) - 2.5 * u
    uu = np.linspace(A, 1 / E, 4001)
    hh = np.array([h(u) for u in uu])
    assert np.all(np.diff(hh) < 0) and h(A) > 0 > h(1 / E) and abs(h(B)) < 1e-12
    assert A + 1 / E > 2 * B
    # the value of one decision maker paid psi(u) = u + J(u): M = Q, checked through the Bellman
    # equation Q(u) = int_u^1 (u/w^2) max(psi(w), Q(w)) dw on a grid
    def Q(u):
        if u <= A:
            return A + 1 / E
        if u <= 1 / E:
            return K(u)
        return u * (math.log(1 / u) + math.log(u) ** 2 / 2)
    for u in (0.05, A, 0.26, B, 0.34, 1 / E, 0.5, 0.8):
        val = quad(lambda w: u / w ** 2 * max(w + J(w), Q(w)), u, 1, points=[A, 1 / E], limit=200)[0]
        assert abs(val - Q(u)) < 1e-8, (u, val, Q(u))
    print('K(e^-3/2) = e^-3/2 + 1/e, K(1/e) = 3/(2e), K(b) = 2b, h decreasing with root b: confirmed')
    print('Bellman equation for the single decision maker: confirmed at 8 dates')


# ---------------------------------------------------------------------------------------------
# The finite game. Position k holds a candidate with probability 1/k, independently, and a
# candidate at k is the best applicant with probability k/n.

def family_dates(n, c):
    x = c * math.exp(math.log(c) ** 2 / 2 - 1)
    return max(2, math.ceil(x * n)), math.ceil(c * n), math.ceil(n / E), x


def family_payoffs(n, c, printed):
    """Exact payoffs of the pair of Proposition (unrfamily) at finite n. Employer 1: take the first
    candidate in [X, C); if the first candidate at or after X is at or after C, decline it and take
    the next. Employer 2, corrected: while 1 has made no offer, take the first candidate at or after
    C; after 1's offer, take the first candidate at or after n/e. Employer 2, as printed before:
    decline before n/e; take the first candidate at or after n/e if it is at or after C, otherwise
    decline it and take the next."""
    X, C, EE, _ = family_dates(n, c)
    # joint state (s1, s2); s1: 0 waiting, 1 take next, 2 done; s2: 0 waiting, 1 armed, 2 done
    prob = {(0, 0): 1.0}
    pay1 = pay2 = 0.0
    contested = 0.0
    for k in range(1, n + 1):
        new = {}
        for (s1, s2), p in prob.items():
            stay = p * (1 - 1.0 / k)
            if stay:
                new[(s1, s2)] = new.get((s1, s2), 0.0) + stay
            q = p / k
            if not q:
                continue
            # employer 1
            a1, t1 = False, s1
            if s1 == 0 and k >= X:
                if k < C:
                    a1, t1 = True, 2
                else:
                    t1 = 1
            elif s1 == 1:
                a1, t1 = True, 2
            # employer 2
            a2, t2 = False, s2
            if printed:
                if s2 == 0 and k >= EE:
                    if k >= C:
                        a2, t2 = True, 2
                    else:
                        t2 = 1
                elif s2 == 1:
                    a2, t2 = True, 2
            else:
                if s2 == 0:
                    if a1:
                        t2 = 1                         # 1 has made her offer: classical rule from now
                    elif k >= C:
                        a2, t2 = True, 2
                elif s2 == 1 and k >= EE:
                    a2, t2 = True, 2
            if a1 and a2:
                contested += q
            elif a1:
                pay1 += q * k / n
            elif a2:
                pay2 += q * k / n
            new[(t1, t2)] = new.get((t1, t2), 0.0) + q
        prob = new
    return pay1, pay2, contested


def family_best_replies(n, c):
    """Best-reply values by backward induction against the corrected pair."""
    X, C, EE, _ = family_dates(n, c)
    # Employer 2 against employer 1's rule, which does not depend on what employer 2 does.
    V = np.zeros((n + 2, 3))                          # V[k][s1], employer 2 still active
    for k in range(n, 0, -1):
        for s1 in (0, 1, 2):
            a1, t1 = False, s1
            if s1 == 0 and k >= X:
                if k < C:
                    a1, t1 = True, 2
                else:
                    t1 = 1
            elif s1 == 1:
                a1, t1 = True, 2
            offer = 0.0 if a1 else k / n
            V[k][s1] = (1 - 1.0 / k) * V[k + 1][s1] + (1.0 / k) * max(offer, V[k + 1][t1])
    br2 = V[1][0]
    # Employer 1 against employer 2's corrected rule. While 1 is active and has made no offer,
    # employer 2 takes the first candidate at or after C: state 0 before that, 2 after.
    U = np.zeros((n + 2, 3))
    for k in range(n, 0, -1):
        for s2 in (0, 2):
            a2, t2 = False, s2
            if s2 == 0 and k >= C:
                a2, t2 = True, 2
            offer = 0.0 if a2 else k / n
            U[k][s2] = (1 - 1.0 / k) * U[k + 1][s2] + (1.0 / k) * max(offer, U[k + 1][t2])
    br1 = U[1][0]
    return br1, br2


def check_family_rules():
    print('== the stationary family: Employer 2 as printed before and as corrected ==')
    print('    c        n   E1 payoff  E1 best   E2 printed  E2 corrected  E2 best   (33): Pi1, Pi2   closed form of the printed rule')
    gains = []
    for c in (1 / E, 0.5, 0.6, C0):
        L = -math.log(c)
        x = c * math.exp(L ** 2 / 2 - 1)
        pi2 = 1 / E - x * (1 - L) ** 2 / 2
        printed_closed = (1 / E) * (1 - (1 - L) ** 2 / 2)
        for n in (2000, 200000):
            p1, p2bad, cont_bad = family_payoffs(n, c, printed=True)
            q1, q2, cont = family_payoffs(n, c, printed=False)
            b1, b2 = family_best_replies(n, c)
            print('%.4f %8d   %.6f  %.6f   %.6f    %.6f     %.6f   %.6f %.6f   %.6f'
                  % (c, n, q1, b1, p2bad, q2, b2, x, pi2, printed_closed))
            assert cont == 0.0 and cont_bad == 0.0
            # dates are integers at finite n, so a best reply can gain a little, of order 1/n^2
            assert -1e-10 < b1 - q1 < 2.0 / n and -1e-10 < b2 - q2 < 2.0 / n, \
                'the corrected pair is not a pair of best replies: gains %.2e %.2e' % (b1 - q1, b2 - q2)
            gains.append((n, b1 - q1, b2 - q2))
            if n == 200000:
                assert abs(q1 - x) < 2e-5 and abs(q2 - pi2) < 2e-5
                assert abs(p2bad - printed_closed) < 2e-5
                if c > 1 / E + 1e-9:
                    assert p2bad < b2 - 1e-3, 'the printed rule should fall short of the best reply'
    print('largest gain from a best reply to the corrected pair: %.1e at n = 2000, %.1e at n = 200000'
          % (max(max(g[1], g[2]) for g in gains if g[0] == 2000),
             max(max(g[1], g[2]) for g in gains if g[0] == 200000)))
    assert max(max(g[1], g[2]) for g in gains if g[0] == 200000) < 1e-8
    # beyond c_0 the pair is not an equilibrium
    for c in (0.80, 0.90):
        q1, q2, _ = family_payoffs(200000, c, printed=False)
        b1, b2 = family_best_replies(200000, c)
        print('c = %.2f > c_0: Employer 2 gains %.4f by deviating' % (c, b2 - q2))
        assert b2 - q2 > 5e-4
    print('at c_0: printed rule %.4f against %.4f' % ((1 / E) * (1 - (1 - L0) ** 2 / 2), B))
    # the payoffs across the family
    for xi in np.linspace(XI0, 1.5, 6):
        p1 = math.exp(-xi)
        p2 = 1 / E + math.exp(-xi) * (xi - 1.5)
        assert p2 >= p1 - 1e-12
        assert abs(p1 + p2 - K(p1)) < 1e-12           # the total is K(x)
    print('across the family Pi_2 >= Pi_1, with equality at xi_0, and Pi_1 + Pi_2 = K(x): confirmed')


# ---------------------------------------------------------------------------------------------
def check_smallest_total():
    print('== the smallest equilibrium total ==')
    print('       n   largest total   bound on the smallest   latest date both may decline')
    for n in (100, 10000, 1000000):
        k = np.arange(1, n + 1, dtype=float)
        w = np.zeros(n + 2)                           # classical value before position k, alone
        for i in range(n, 0, -1):
            w[i] = (1 - 1.0 / i) * w[i + 1] + (1.0 / i) * max(i / n, w[i + 1])
        psi = k / n + w[2:n + 2]                      # psi[k-1]: first offer at k, the other then alone
        M = np.zeros(n + 2)
        for i in range(n, 0, -1):
            M[i] = (1 - 1.0 / i) * M[i + 1] + (1.0 / i) * max(psi[i - 1], M[i + 1])
        # what the rule of Proposition (unrstructure)(iv) guarantees: the best date for it
        safe = np.minimum(k / n, w[2:n + 2])
        tail = np.concatenate((np.cumsum((safe / (k * np.maximum(k - 1, 1)))[::-1])[::-1], [0.0]))
        G = max((a - 1) * tail[a - 1] for a in range(2, n + 1))
        m = np.zeros(n + 2)
        latest = 0
        for i in range(n, 0, -1):
            if i / n < G:                             # an offer here is worse than the guarantee
                choice = m[i + 1]
            elif 2.0 * i / n > M[i + 1]:              # both cannot decline: each would take him
                choice = psi[i - 1]
            else:
                latest = max(latest, i)
                choice = min(psi[i - 1], m[i + 1])
            m[i] = (1 - 1.0 / i) * m[i + 1] + (1.0 / i) * choice
        print('%8d   %.6f        %.6f                %.6f' % (n, M[1], m[1], latest / n))
    print('limits:    %.6f        %.6f                %.6f' % (A + 1 / E, 2 * B, B))
    assert abs(M[1] - (A + 1 / E)) < 1e-5 and abs(m[1] - 2 * B) < 1e-5 and abs(latest / n - B) < 1e-5
    # every total between the two bounds is attained in the stationary family: K is continuous
    assert abs(K(B) - 2 * B) < 1e-12 and abs(K(A) - (A + 1 / E)) < 1e-12


# ---------------------------------------------------------------------------------------------
def coin_pair():
    w = brentq(lambda v: 2 * math.log(v) + 1 - 1 / (2 * E * v), 0.2, 0.999, xtol=1e-15)
    return w / E, w * w


def check_coin_humps():
    print('== coin tie-breaking: best replies over both humps ==')
    x, y = coin_pair()
    lead = lambda z, t: z / 2 * math.log(t) - z * math.log(z)         # own z below the rival's t
    follow = lambda z, t: -(z - t / 2) * math.log(z)                  # own z above the rival's t
    zz = np.linspace(1e-6, 1 - 1e-9, 2000001)
    # against y: the equilibrium reply is x, on the lower hump; the best threshold above y
    below = zz[zz < y]
    above = zz[zz > y]
    best_low_y = max(lead(z, y) for z in below[::10])
    best_high_y = max(follow(z, y) for z in above[::10])
    # against x: the equilibrium reply is y, on the upper hump; the best threshold below x
    below = zz[zz < x]
    above = zz[zz > x]
    best_low_x = max(lead(z, x) for z in below[::10])
    best_high_x = max(follow(z, x) for z in above[::10])
    print('x = %.6f  y = %.6f  leader %.6f  follower %.6f' % (x, y, lead(x, y), follow(y, x)))
    print('against y: best below %.6f (at x: %.6f), best above %.6f' % (best_low_y, lead(x, y), best_high_y))
    print('against x: best above %.6f (at y: %.6f), best below %.6f (closed form sqrt(x)/e = %.6f)'
          % (best_high_x, follow(y, x), best_low_x, math.sqrt(x) / E))
    assert abs(best_low_y - x) < 1e-9 and best_high_y < x
    assert abs(best_high_x - follow(y, x)) < 1e-9 and best_low_x < follow(y, x)
    # a common threshold t: left derivative -ln(t)/2 - 1 >= 0 needs t <= e^-2, right derivative
    # -1/2 - ln t <= 0 needs t >= e^-1/2
    assert math.exp(-2) < math.exp(-0.5)
    return best_high_y, best_low_x


# ---------------------------------------------------------------------------------------------
def many_profile(m):
    rho = [0.0]
    for _ in range(m):
        rho.append(math.exp(rho[-1] - 1))
    x = [0.0] * (m + 2)
    x[m + 1] = 1.0
    for j in range(m, 0, -1):
        x[j] = rho[j] * x[j + 1]
    return x


def check_many_best_replies():
    print('== m employers: the largest gain from moving one threshold anywhere in (0,1) ==')
    worst = 0.0
    for m in (2, 3, 4, 5, 6, 7, 8, 9, 10, 20, 40):
        x = many_profile(m)
        gain_m = 0.0
        for j in range(1, m + 1):
            own = (x[j] - x[j - 1]) * math.log(x[j + 1] / x[j])
            others = [0.0] + [x[i] for i in range(1, m + 1) if i != j] + [1.0]
            z = np.linspace(1e-7, 1 - 1e-7, 20000)
            idx = np.searchsorted(others, z, side='right')
            lo = np.array(others)[idx - 1]
            hi = np.array(others)[idx]
            pay = (z - lo) * np.log(hi / z)
            gain_m = max(gain_m, float(pay.max() - own))
        worst = max(worst, gain_m)
        print('m = %2d: largest gain %.2e' % (m, gain_m))
    assert worst < 1e-9
    return worst


# ---------------------------------------------------------------------------------------------
def harmonic(n):
    H = np.zeros(n + 2)
    H[1:] = np.cumsum(1.0 / np.arange(1, n + 2))
    return H


def finite_equilibria(n):
    """All pairs r < s of thresholds that are mutual best replies in the finite game."""
    H = harmonic(n)
    Hm = lambda i: H[i] if i > 0 else 0.0

    def p1(r, s):
        return 1.0 / n if r == 1 else (r - 1) / n * (Hm(s - 2) - Hm(r - 2))

    def p2(s, r):
        return (s - r) / n * (Hm(n - 1) - Hm(s - 2))

    def pay(own, other):
        if own == other:
            return 0.0
        return p1(own, other) if own < other else p2(own, other)

    best = {}
    for t in range(1, n + 1):
        vals = [pay(z, t) for z in range(1, n + 1)]
        best[t] = max(vals)
    out = []
    for r in range(1, n):
        for s in range(r + 1, n + 1):
            if pay(r, s) >= best[s] - 1e-13 and pay(s, r) >= best[r] - 1e-13:
                out.append((r, s, p1(r, s), p2(s, r)))
    return out


def check_marks():
    print('== numbers whose mark was wrong ==')
    p1, p2 = XS, -(YS - XS) * math.log(YS)
    print('coin: (Pi_1 + Pi_2)/2 = %.9f  (approximate)' % ((p1 + p2) / 2))
    print('naive mixture: %.9f and %.9f  (approximate)' % (p1 / 2, p2 / 2))
    print('D = (2 - 1/e) y* = %.9f  (approximate)' % ((2 - 1 / E) * YS))
    eq10 = finite_equilibria(10)
    print('n = 10 equilibria:', [(r, s) for r, s, _, _ in eq10], ' r/n = 1/5 and s/n = 1/2 exactly')
    assert (2, 5) in [(r, s) for r, s, _, _ in eq10]
    r, s, a, b = [e for e in eq10 if e[:2] == (2, 5)][0]
    print('n = 10, first equilibrium: total %.6f against the limit %.6f, excess %.1f per cent'
          % (a + b, p1 + p2, 100 * ((a + b) / (p1 + p2) - 1)))
    lim = p1 + p2
    worst = {}
    for n in list(range(150, 501)):
        worst[n] = max(abs(a + b - lim) / lim for _, _, a, b in finite_equilibria(n))
    last_bad = max(n for n in worst if worst[n] >= 0.01)
    print('the gap is at least 1 per cent for the last time at n = %d (%.3f per cent); at n = 199 it is %.3f per cent;'
          % (last_bad, 100 * worst[last_bad], 100 * worst[199]))
    print('  largest gap over n = 199..500: %.3f per cent' % (100 * max(worst[n] for n in range(199, 501))))
    assert last_bad == 198 and all(worst[n] < 0.01 for n in range(199, 501))
    print('x* = %.9f  y* = %.9f  (approximate)' % (XS, YS))
    eq100 = finite_equilibria(100)
    print('n = 100 equilibria:', [(r, s, round(a, 4), round(b, 4)) for r, s, a, b in eq100])


def planner_total(m):
    def neg(v):
        x = np.concatenate(([0.0], np.sort(np.clip(v, 1e-300, 1.0)), [1.0]))
        tot = 0.0
        for j in range(1, m + 1):
            if x[j] > 0 and x[j] > x[j - 1]:
                tot += (x[j] - x[j - 1]) * math.log(x[j + 1] / x[j])
        return -tot
    best = None
    rng = np.random.default_rng(7)
    for trial in range(40):
        # late thresholds near the two-employer plan, early ones geometrically small
        start = np.sort(np.exp(-rng.uniform(0.2, 18.0, size=m)))
        start[-1] = rng.uniform(0.45, 0.65)
        if m >= 2:
            start[-2] = rng.uniform(0.05, 0.2)
        res = minimize(lambda lv: neg(np.exp(lv)), np.log(start), method='Nelder-Mead',
                       options={'xatol': 1e-13, 'fatol': 1e-16, 'maxiter': 40000, 'maxfev': 40000})
        if best is None or res.fun < best.fun:
            best = res
    return -best.fun, np.sort(np.exp(best.x))


def check_hand_typed():
    print('== numbers typed by hand in the text ==')
    p1, p2 = XS, -(YS - XS) * math.log(YS)
    print('1/e as a percentage: %.2f  ("the first 37 per cent")' % (100 / E))
    print('(ln y*)^2 / 2 = %.5f  ("a fifth of her payoff")' % (math.log(YS) ** 2 / 2))
    # Proposition (Wmono): W_3, eps_3 and the two sides of (Wcond) at m = 2
    rho = [0.0]
    for _ in range(4):
        rho.append(math.exp(rho[-1] - 1))
    eps = [1 - r for r in rho]
    W2 = p1 + p2
    W3 = rho[3] * (W2 + eps[2] ** 2)
    print('W_3 = %.7f  eps_3 = %.7f  W_2 = %.7f  eps_2^2/(e^eps_2 - 1) = %.7f'
          % (W3, eps[3], W2, eps[2] ** 2 / (math.exp(eps[2]) - 1)))
    for m in (1, 2, 3, 4, 5, 6):
        tot, xs = planner_total(m)
        print('planner, m = %d: total %.7f  smallest thresholds %s'
              % (m, tot, ' '.join('%.2e' % v for v in xs[:2])))
    # duration: the ratio of C_m/W_m to 5m^2/36 at m = 50
    m = 50
    x = many_profile(m)
    Cm = sum(x[j] * (1 + math.log(1 / x[j])) for j in range(1, m + 1))
    Wm = sum((x[j] - x[j - 1]) * math.log(x[j + 1] / x[j]) for j in range(1, m + 1))
    print('m = 50: (C_m/W_m)/(5m^2/36) = %.3f' % ((Cm / Wm) / (5 * m * m / 36)))
    x10 = many_profile(10)
    W10 = sum((x10[j] - x10[j - 1]) * math.log(x10[j + 1] / x10[j]) for j in range(1, 11))
    print('W_10 = %.4f  ("one chance in four")' % W10)
    print('rounded continuous pair at n = 100: (%d, %d)' % (round(100 * XS), round(100 * YS)))
    print('coin over mixed: taken from the macros of the paper, not recomputed here')


# ---------------------------------------------------------------------------------------------
def write_macros(coin_high_y, coin_low_x):
    lines = [
        '%% Written by scripts/independent_checks.py. Do not edit: re-run the script.',
        '\\newcommand{\\csUnrMinTotal}{%.4f}%%      2e^{-xi_0}, the smallest equilibrium total' % (2 * B),
        '\\newcommand{\\csCoinTieOffFollow}{%.4f}%% coin: the best threshold above the follower\'s, against her' % coin_high_y,
        '\\newcommand{\\csCoinTieOffLead}{%.4f}%%   coin: the best threshold below the leader\'s, against her' % coin_low_x,
    ]
    os.makedirs(os.path.dirname(MACRO_OUT), exist_ok=True)
    with open(MACRO_OUT, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print('wrote %s' % MACRO_OUT)
    for ln in lines[1:]:
        print('  ' + ln)


def main():
    check_closed_forms()
    check_family_rules()
    check_smallest_total()
    hy, lx = check_coin_humps()
    check_many_best_replies()
    check_marks()
    check_hand_typed()
    write_macros(hy, lx)
    print('all checks passed')


if __name__ == '__main__':
    main()
