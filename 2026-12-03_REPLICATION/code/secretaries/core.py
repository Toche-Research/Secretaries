"""The competitive secretary problem: exact finite-n probabilities, the continuous limit, the
m-employer recursion, and the simulators used to check all of them.

Nothing in this module is assumed. The exact probabilities of a threshold pair are available three
ways, deliberately: as the closed form of the note, as a direct sum over the two order statistics
that drive the bookkeeping, and as a count over permutations. Scripts compare the three.

Conventions. There are n candidates in a uniformly random order; only relative ranks are observed
and there is no recall. A threshold rule t rejects positions 1..t-1 and then takes the first
relative best (the first "record"): position 1 counts as a record, so t=1 means "take the first
candidate". Both employers watch the same sequence. An employer wins when he, and not the other,
names the overall best.
"""
import math
from fractions import Fraction

import numpy as np

# ---------------------------------------------------------------------------
# Harmonic numbers
# ---------------------------------------------------------------------------


def H(m, exact=False):
    """The harmonic number H_m, and 0 for m <= 0.

    The closed forms of the note carry H_{r-2}, which is H_0 = 0 at r = 2 and would be H_{-1} at
    r = 1. Returning 0 for every non-positive argument is what makes the r = 2 case come out right;
    r = 1 is a genuine exception and is handled in win_prob_exact, not here.
    """
    if m <= 0:
        return Fraction(0) if exact else 0.0
    if exact:
        return sum(Fraction(1, i) for i in range(1, m + 1))
    return sum(1.0 / i for i in range(1, m + 1))


# ---------------------------------------------------------------------------
# 1. The closed forms of section 2
# ---------------------------------------------------------------------------


def P1_closed(n, r, s, exact=False):
    """P_1(r,s) = ((r-1)/n) (H_{s-2} - H_{r-2}): the lower threshold r wins, r < s.

    This is the classical secretary payoff with horizon s-1. It is correct for r >= 2 only; at
    r = 1 the closed form returns 0 and the truth is 1/n, because the overall best can sit at
    position 1, where the leader takes it and the follower is not yet active. See win_prob_exact.
    """
    one = Fraction(1) if exact else 1.0
    return (one * (r - 1) / n) * (H(s - 2, exact) - H(r - 2, exact))


def P2_closed(n, s, r, exact=False):
    """P_2(s,r) = ((s-r)/n) (H_{n-1} - H_{s-2}): the upper threshold s wins, r < s.

    The classical problem run from s on, with the usual s-1 replaced by s-r: only a running maximum
    sitting in positions r..s-1 leaves the follower alone in the market.
    """
    one = Fraction(1) if exact else 1.0
    return (one * (s - r) / n) * (H(n - 1, exact) - H(s - 2, exact))


# ---------------------------------------------------------------------------
# 2. The same probabilities from the bookkeeping, as a direct double sum
# ---------------------------------------------------------------------------


def win_prob_exact(n, t, u, exact=True):
    """The exact probability that the employer with threshold t wins against an opponent at u.

    Computed from the bookkeeping of section 1 rather than from a closed form: with the overall
    best at position k and v the position of the best of the first k-1, the employers who take
    candidate k are exactly the thresholds in the interval (v, k]. The sum runs over k, and over
    the v that make t the only taker; v is uniform on 1..k-1 given k, and k is uniform on 1..n.

    Equal thresholds always name the same candidate, so both lose and this returns 0.
    """
    one = Fraction(1) if exact else 1.0
    if t == u:
        return one * 0
    total = one * 0
    for k in range(1, n + 1):
        if t > k:
            continue                      # not yet active when the best goes by
        if k == 1:
            # No prefix, so no v: the employer takes position 1 if and only if his threshold is 1.
            if t == 1 and u != 1:
                total += one / n
            continue
        # v ranges over 1..k-1 uniformly. t takes k iff v < t; u takes k iff v < u and u <= k.
        lo, hi = 1, k - 1                  # inclusive range of v
        count = 0
        for v in range(lo, hi + 1):
            if not (v < t):
                continue
            if u <= k and v < u:
                continue                   # both take k: a collision, nobody wins
            count += 1
        total += (one * count) / (n * (k - 1))
    return total


def win_prob_from_closed(n, t, u, exact=False):
    """The same probability, assembled from the two closed forms, with the r=1 exception."""
    one = Fraction(1) if exact else 1.0
    if t == u:
        return one * 0
    r, s = min(t, u), max(t, u)
    if t == r:
        if r == 1:
            return one / n                 # the closed form is wrong here; see P1_closed
        return P1_closed(n, r, s, exact)
    return P2_closed(n, s, r, exact)


def payoff_matrix_exact(n, exact=False):
    """The n x n matrix of win probabilities, entry (t-1, u-1) being the payoff to threshold t."""
    if exact:
        return [[win_prob_exact(n, t, u, True) for u in range(1, n + 1)]
                for t in range(1, n + 1)]
    A = np.zeros((n, n))
    for t in range(1, n + 1):
        for u in range(1, n + 1):
            A[t - 1, u - 1] = float(win_prob_exact(n, t, u, False))
    return A


# ---------------------------------------------------------------------------
# 3. Counting over permutations, and Monte Carlo: the rules actually played out
# ---------------------------------------------------------------------------


def pick_position(order, t):
    """The position (1-based) the threshold rule t stops at, or None if it never stops.

    `order` is a sequence of distinct values; larger is better.
    """
    n = len(order)
    best_so_far = -math.inf
    for i in range(1, n + 1):
        v = order[i - 1]
        if i >= t and v > best_so_far:
            return i
        if v > best_so_far:
            best_so_far = v
    return None


def enumerate_pair(n, t, u):
    """Exact (P(t wins), P(u wins), P(collision on the best), P(nobody takes the best)) by
    enumerating all n! orders with exact rational arithmetic."""
    from itertools import permutations
    wt = wu = coll = 0
    total = 0
    for order in permutations(range(n)):
        total += 1
        best = order.index(n - 1) + 1
        pt, pu = pick_position(order, t), pick_position(order, u)
        if pt == best and pu == best:
            coll += 1
        elif pt == best:
            wt += 1
        elif pu == best:
            wu += 1
    f = Fraction(1, total)
    return wt * f, wu * f, coll * f, 1 - (wt + wu + coll) * f


def simulate_pair(n, t, u, trials, rng):
    """Monte Carlo frequencies (P(t wins), P(u wins)), the rules played out on random orders."""
    wt = wu = 0
    for _ in range(trials):
        order = rng.permutation(n)
        best = int(np.argmax(order)) + 1
        pt, pu = pick_position(order, t), pick_position(order, u)
        if pt == best and pu == best:
            continue
        if pt == best:
            wt += 1
        elif pu == best:
            wu += 1
    return wt / trials, wu / trials


def simulate_grid(n, pairs, trials, rng, batch=20000):
    """Monte Carlo for many threshold pairs at once, vectorized over orders.

    For each random order the positions of the records are found once, and every threshold's pick
    is read off as the first record at or after it; that is the same rule as pick_position, done
    for all thresholds in one pass. Returns a dict pair -> (freq t wins, freq u wins).
    """
    thresholds = sorted({t for p in pairs for t in p})
    idx = {t: i for i, t in enumerate(thresholds)}
    tarr = np.array(thresholds)
    wins = np.zeros((len(pairs), 2))
    done = 0
    while done < trials:
        m = min(batch, trials - done)
        done += m
        # m random orders of 0..n-1
        orders = np.argsort(np.random.default_rng(rng.integers(1 << 62)).random((m, n)), axis=1)
        runmax = np.maximum.accumulate(orders, axis=1)
        # position i (0-based) is a record iff it equals the running maximum and (i==0 or it beats
        # the previous running maximum)
        rec = np.empty((m, n), dtype=bool)
        rec[:, 0] = True
        rec[:, 1:] = orders[:, 1:] > runmax[:, :-1]
        best = np.argmax(orders, axis=1)                       # 0-based position of the best
        # next record at or after each position, as a 1-based position; n+1 means "never stops"
        nxt = np.full((m, n + 1), n + 1, dtype=np.int32)
        for i in range(n - 1, -1, -1):
            nxt[:, i] = np.where(rec[:, i], i + 1, nxt[:, i + 1])
        picks = nxt[:, tarr - 1]                               # (m, len(thresholds)), 1-based
        hit = picks == (best[:, None] + 1)
        for j, (t, u) in enumerate(pairs):
            ht, hu = hit[:, idx[t]], hit[:, idx[u]]
            wins[j, 0] += np.count_nonzero(ht & ~hu)
            wins[j, 1] += np.count_nonzero(hu & ~ht)
    return {p: (wins[j, 0] / trials, wins[j, 1] / trials) for j, p in enumerate(pairs)}


# ---------------------------------------------------------------------------
# 4. The continuous limit
# ---------------------------------------------------------------------------


def pi_leader(x, y):
    """The lower threshold's payoff x ln(y/x), x < y."""
    return x * math.log(y / x)


def pi_follower(y, x):
    """The upper threshold's payoff -(y-x) ln y, x < y."""
    return -(y - x) * math.log(y)


def payoff(z, t):
    """Own payoff at own threshold z against an opponent at t: the two-hump function."""
    if z == t:
        return 0.0
    if z < t:
        return pi_leader(z, t)
    return pi_follower(z, t)


def leader_br(y):
    """The lower role's best response, y/e."""
    return y / math.e


def follower_br(x, tol=1e-15):
    """The upper role's best response: the y > x solving ln y = x/y - 1, by bisection.

    g(y) = ln y - x/y + 1 is increasing on (0,1], negative at y = x (ln x < 0 and -1+1 = 0 gives
    g(x) = ln x < 0) and positive at y = 1 (g(1) = 1 - x > 0), so the root is unique and bracketed.
    """
    lo, hi = x, 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if math.log(mid) - x / mid + 1.0 < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def nash_pair():
    """(x*, y*) = (e^{1/e-1}/e, e^{1/e-1}) and the two payoffs."""
    y = math.exp(1.0 / math.e - 1.0)
    x = y / math.e
    return x, y, pi_leader(x, y), pi_follower(y, x)


def welfare(x, y):
    """W(x,y) = 2x ln y - x ln x - y ln y, the sum of the two payoffs for x < y."""
    return 2 * x * math.log(y) - x * math.log(x) - y * math.log(y)


def joint_optimum(tol=1e-15):
    """The jointly optimal pair: x = y^2/e and ln y = 2y/e - 1, solved by bisection in y."""
    def g(y):
        return math.log(y) - 2 * y / math.e + 1.0
    lo, hi = 0.3, 0.99          # g(0.3) < 0 ... g is not monotone, so bracket the upper root
    # g(y) = 0 has the trivial-looking root structure: g is concave with g(y)->-inf at 0.
    # Bracket by scanning, then bisect on the sign change.
    ys = np.linspace(1e-6, 1.0, 200001)
    vals = np.array([math.log(v) - 2 * v / math.e + 1.0 for v in ys])
    roots = []
    for i in range(len(ys) - 1):
        if vals[i] == 0.0:
            roots.append(ys[i])
        elif vals[i] * vals[i + 1] < 0:
            lo, hi = ys[i], ys[i + 1]
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if (math.log(mid) - 2 * mid / math.e + 1.0) * vals[i] > 0:
                    lo = mid
                else:
                    hi = mid
                if hi - lo < tol:
                    break
            roots.append(0.5 * (lo + hi))
    # The relevant root is the one with x = y^2/e < y, i.e. y < e; both roots satisfy that, so
    # take the one that maximizes W.
    best = max(roots, key=lambda y: welfare(y * y / math.e, y))
    y = best
    x = y * y / math.e
    return x, y, pi_leader(x, y), pi_follower(y, x), welfare(x, y), roots


# ---------------------------------------------------------------------------
# 5. m employers
# ---------------------------------------------------------------------------


def rho_sequence(m):
    """rho_1..rho_m from rho_j = exp(rho_{j-1} - 1) with rho_0 = 0."""
    rho = [0.0]
    for _ in range(m):
        rho.append(math.exp(rho[-1] - 1.0))
    return rho                               # rho[0] = 0, rho[j] for j = 1..m


def many_employers(m):
    """Thresholds x_1..x_m, payoffs Pi_1..Pi_m and the total, for m employers.

    x_j = prod_{i=j}^m rho_i and Pi_j = x_j (1 - rho_{j-1})^2, with x_{m+1} = 1.
    """
    rho = rho_sequence(m)
    x = [0.0] * (m + 2)
    x[m + 1] = 1.0
    for j in range(m, 0, -1):
        x[j] = rho[j] * x[j + 1]
    pi = [0.0] * (m + 1)
    for j in range(1, m + 1):
        pi[j] = x[j] * (1.0 - rho[j - 1]) ** 2
    return x, pi, sum(pi[1:]), rho


def many_payoff_direct(x, j):
    """Pi_j = (x_j - x_{j-1}) ln(x_{j+1}/x_j) read straight off section 9, for a given threshold
    vector x indexed 0..m+1 with x_0 = 0 and x_{m+1} = 1."""
    return (x[j] - x[j - 1]) * math.log(x[j + 1] / x[j])


def simulate_many(n, thresholds, trials, rng, batch=20000):
    """Monte Carlo win frequencies for m employers with integer thresholds on n candidates."""
    tarr = np.array(sorted(thresholds))
    m = len(tarr)
    wins = np.zeros(m)
    done = 0
    while done < trials:
        b = min(batch, trials - done)
        done += b
        orders = np.argsort(np.random.default_rng(rng.integers(1 << 62)).random((b, n)), axis=1)
        runmax = np.maximum.accumulate(orders, axis=1)
        rec = np.empty((b, n), dtype=bool)
        rec[:, 0] = True
        rec[:, 1:] = orders[:, 1:] > runmax[:, :-1]
        best = np.argmax(orders, axis=1)
        nxt = np.full((b, n + 1), n + 1, dtype=np.int32)
        for i in range(n - 1, -1, -1):
            nxt[:, i] = np.where(rec[:, i], i + 1, nxt[:, i + 1])
        picks = nxt[:, tarr - 1]
        hit = picks == (best[:, None] + 1)
        alone = hit.sum(axis=1) == 1
        wins += (hit & alone[:, None]).sum(axis=0)
    return wins / trials


# ---------------------------------------------------------------------------
# 6. Symmetric games: the discretized mixed equilibrium and the small-n games
# ---------------------------------------------------------------------------


def grid_matrix(xs):
    """The symmetric payoff matrix of the discretized continuous game.

    A_ij = x_i ln(x_j/x_i) for x_i < x_j, (x_i - x_j) ln(1/x_i) for x_i > x_j, 0 on the diagonal.
    """
    xs = np.asarray(xs, dtype=float)
    X, Y = np.meshgrid(xs, xs, indexing='ij')
    A = np.where(X < Y, X * np.log(np.where(Y > 0, Y, 1.0) / np.where(X > 0, X, 1.0)),
                 (X - Y) * (-np.log(np.where(X > 0, X, 1.0))))
    np.fill_diagonal(A, 0.0)
    return A


def replicator(A, p0, steps=200000, dt=0.01):
    """Discrete replicator dynamics on a symmetric game, from p0."""
    p = np.array(p0, dtype=float)
    p /= p.sum()
    for _ in range(steps):
        u = A @ p
        ubar = p @ u
        p = p * (1.0 + dt * (u - ubar))
        p = np.maximum(p, 0.0)
        s = p.sum()
        if s <= 0:
            raise RuntimeError('replicator collapsed')
        p /= s
    return p


def fictitious_play(A, p0, steps=200000):
    """Fictitious play on a symmetric game: the empirical distribution of best responses."""
    n = A.shape[0]
    counts = np.array(p0, dtype=float) * 10.0
    for k in range(steps):
        belief = counts / counts.sum()
        i = int(np.argmax(A @ belief))
        counts[i] += 1.0
    return counts / counts.sum()


def eq_check(A, p, tol=1e-9):
    """How far p is from a symmetric equilibrium: the payoffs and the largest gain from deviating.

    Returns (value, max deviation gain, spread of payoffs on the support, support indices).
    """
    u = A @ p
    v = float(p @ u)
    supp = np.where(p > tol)[0]
    spread = float(u[supp].max() - u[supp].min()) if len(supp) else 0.0
    return v, float(u.max() - v), spread, supp, u


def lemke_howson_symmetric(A, tries=40, seed=0, steps=400000, dt=0.02):
    """A symmetric equilibrium of a symmetric game, by replicator dynamics from several starts
    followed by a support-based Newton polish.

    Replicator dynamics converges to a rest point, which for these matrices is a symmetric
    equilibrium; the polish then solves the equal-payoff linear system on the support exactly, so
    that the reported distribution satisfies the equilibrium conditions to machine precision rather
    than to the tolerance of the dynamics.
    """
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    best = None
    for k in range(tries):
        if k == 0:
            p0 = np.ones(n)
        elif k == 1:
            p0 = np.linspace(1.0, 0.01, n)
        else:
            p0 = rng.random(n) ** 2 + 1e-6
        p = replicator(A, p0, steps=steps, dt=dt)
        p = polish(A, p)
        v, gain, spread, supp, u = eq_check(A, p)
        score = max(gain, spread)
        if best is None or score < best[0]:
            best = (score, p.copy(), v, supp)
    return best[1]


def polish(A, p, tol=1e-6, rounds=60):
    """Solve the equal-payoff system on the apparent support of p, dropping strategies that go
    negative, until a genuine equilibrium candidate is left."""
    n = A.shape[0]
    supp = np.where(p > tol * p.max())[0]
    for _ in range(rounds):
        k = len(supp)
        if k == 0:
            return p
        if k == 1:
            q = np.zeros(n)
            q[supp[0]] = 1.0
            return q
        # unknowns: q on the support, and the common value v
        M = np.zeros((k + 1, k + 1))
        b = np.zeros(k + 1)
        M[:k, :k] = A[np.ix_(supp, supp)]
        M[:k, k] = -1.0
        M[k, :k] = 1.0
        b[k] = 1.0
        try:
            sol = np.linalg.solve(M, b)
        except np.linalg.LinAlgError:
            sol, *_ = np.linalg.lstsq(M, b, rcond=None)
        q = sol[:k]
        if q.min() >= -1e-12:
            out = np.zeros(n)
            out[supp] = np.maximum(q, 0.0)
            out /= out.sum()
            return out
        supp = supp[q > -1e-12] if np.any(q > -1e-12) else supp[:1]
    out = np.zeros(n)
    out[supp] = 1.0 / len(supp)
    return out


def symmetric_support_enumeration(A, max_support=None, tol=1e-10):
    """All symmetric equilibria of a small symmetric game, by enumerating supports.

    For each candidate support the equal-payoff system is solved; the solution is kept if it is a
    distribution on that support and no strategy outside it does better. Exact in the sense that
    nothing is found by iteration, so it is the right tool for the n = 2, 3, 4 games.
    """
    from itertools import combinations
    n = A.shape[0]
    max_support = n if max_support is None else max_support
    found = []
    for size in range(1, max_support + 1):
        for supp in combinations(range(n), size):
            supp = list(supp)
            k = len(supp)
            M = np.zeros((k + 1, k + 1))
            b = np.zeros(k + 1)
            M[:k, :k] = A[np.ix_(supp, supp)]
            M[:k, k] = -1.0
            M[k, :k] = 1.0
            b[k] = 1.0
            try:
                sol = np.linalg.solve(M, b)
            except np.linalg.LinAlgError:
                continue
            q, v = sol[:k], sol[k]
            if q.min() < -tol:
                continue
            p = np.zeros(n)
            p[supp] = np.maximum(q, 0.0)
            if abs(p.sum() - 1.0) > 1e-8:
                continue
            p /= p.sum()
            u = A @ p
            if u.max() > v + 1e-8:
                continue
            found.append((p, float(v)))
    return found
