"""How long the search takes: the stopping time of a threshold rule, alone and in competition.

An employer using threshold `t` makes an offer to the first candidate at position `t` or later, so
her stopping position is the first record of the sequence at or after `t`, and the number of
applicants she interviews is that position, or `n` if no record falls in `[t, n]` and she makes no
offer at all.  Everything here follows from one fact about a uniform random permutation: position
`k` is a record independently across `k`, with probability `1/k`.  Hence

    P(no record in [t, k]) = prod_{j=t}^{k} (1 - 1/j) = (t-1)/k,

which telescopes exactly and is the survival function of the stopping time.  Nothing in this module
is asymptotic except the functions whose names say so.

The module deliberately recomputes from the record structure rather than from `core`, so that the
checks in `scripts/duration.py` compare two independent routes to the same number: the closed forms
here, and the rules played out on explicit permutations by `core.pick_position`.
"""
import math
from fractions import Fraction

import numpy as np

from . import core


# ----------------------------------------------------------------- finite n, one threshold

def survival(n, t, k):
    """P(N_t > k): the employer with threshold t has interviewed more than k applicants.

    N_t is the number interviewed, which is n when no candidate appears at or after t, so N_t <= n
    always and the survival function is zero from k = n on.  Below that it is (t-1)/k, the
    probability that no record falls in [t, k].  The cap matters: (t-1)/n is the probability of
    making no offer, and that mass sits at N_t = n rather than beyond it.
    """
    if k < t - 1:
        return 1.0
    if k >= n:
        return 0.0
    if t == 1:
        return 0.0 if k >= 1 else 1.0
    return (t - 1) / k


def pmf(n, t, k):
    """P(N_t = k), for t <= k <= n.

    Below n this is (t-1)/(k(k-1)), the chance that the first record at or after t sits at k.  At
    k = n it also carries the no-offer mass (t-1)/n, and the two together give (t-1)/(n-1).
    """
    if k < t or k > n:
        return 0.0
    if t == 1:
        return 1.0 if k == 1 else 0.0
    if k == n:
        return (t - 1) / (n - 1)
    return (t - 1) / (k * (k - 1))


def offer_pmf(n, t, k):
    """P(the offer is made at position k): the defective law, with mass 1 - (t-1)/n."""
    if k < t or k > n or t == 1:
        return (1.0 if (t == 1 and k == 1) else 0.0)
    return (t - 1) / (k * (k - 1))


def no_offer_prob(n, t):
    """P(no record at or after t), so the employer interviews everybody and hires nobody.

    This is a sub-event of {N_t = n}: she also interviews all n when her first record happens to be
    the last applicant, and then she does make an offer.
    """
    return 0.0 if t == 1 else (t - 1) / n


def mean_interviews(n, t, exact=False):
    """E[number interviewed] = (t-1)[1 + H_{n-1} - H_{t-2}] for t >= 2, and 1 for t = 1.

    The employer who makes no offer is counted as interviewing all n, which is what she does.
    """
    if t == 1:
        return Fraction(1) if exact else 1.0
    if exact:
        return Fraction(t - 1) * (1 + core.H(n - 1, exact=True) - core.H(t - 2, exact=True))
    return (t - 1) * (1.0 + core.H(n - 1) - core.H(t - 2))


def mean_interviews_by_sum(n, t):
    """The same expectation summed term by term from the mass function, as an independent check."""
    return sum(k * pmf(n, t, k) for k in range(t, n + 1))


def quantile(n, t, p):
    """The smallest k with P(N_t <= k) >= p: the lower p-quantile.

    P(N_t <= k) = 1 - (t-1)/k below n, so the answer is ceil((t-1)/(1-p)), capped at n.  At p = 1/2
    the inequality holds with equality at k = 2(t-1), so the median is not unique when 2t-1 <= n:
    both 2(t-1) and 2(t-1)+1 are medians, and this returns the lower one.
    """
    if t == 1:
        return 1
    if p >= 1.0 - (t - 1) / n:
        return n
    return min(n, max(t, math.ceil((t - 1) / (1.0 - p))))


def median_interviews(n, t):
    """The lower median number interviewed: twice the number passed over, capped at n."""
    return quantile(n, t, 0.5)


# ----------------------------------------------------------------- finite n, two thresholds

def stopping_pair(n, r, s):
    """(E[interviews by the employer at r], E[interviews by the employer at s]).

    Neither expectation depends on the other threshold: each employer stops at her own first record
    at or after her own threshold whatever the other does.  The pair is returned together because
    that invariance is the point, and `scripts/duration.py` tests it.
    """
    return mean_interviews(n, r), mean_interviews(n, s)


def market_mean(n, r, s):
    """E[interviews before the market clears] = E[interviews by the employer with the higher
    threshold], because her stopping position is never earlier than the other's."""
    return mean_interviews(n, max(r, s))


def effort_mean(n, r, s):
    """E[total interviews conducted], counting an applicant twice when both employers see him."""
    return mean_interviews(n, r) + mean_interviews(n, s)


# ----------------------------------------------------------------- the continuous limit

def mu(x):
    """The limiting expected fraction of the field interviewed by a threshold rule at x."""
    if x <= 0.0:
        return 0.0
    return x * (1.0 - math.log(x))


def mu_median(x):
    """The limiting median fraction interviewed: twice the threshold, capped at the whole field."""
    return min(2.0 * x, 1.0)


def survival_cont(x, u):
    """P(fraction interviewed > u) in the limit.

    One below the threshold, x/u on [x, 1), and zero from u = 1 on: the limit law has an atom of
    mass x at u = 1, which is the limiting probability of making no offer.
    """
    if u < x:
        return 1.0
    if u >= 1.0:
        return 0.0
    return x / u if u > 0 else 1.0


def interviews_per_success(effort, success):
    """Interviews conducted per best applicant found, in units of the whole field."""
    return effort / success


def lone_searcher():
    """The classical benchmark: threshold, mean and median interviewed, success, interviews/success."""
    x = 1.0 / math.e
    return dict(x=x, mean=mu(x), median=mu_median(x), success=1.0 / math.e,
                per_success=mu(x) / (1.0 / math.e))


def pair_summary(x, y):
    """Durations and costs for any ordered pair of thresholds x < y in the continuous problem."""
    assert 0.0 < x < y <= 1.0, (x, y)
    lead, follow = mu(x), mu(y)
    success = core.pi_leader(x, y) + core.pi_follower(y, x)
    return dict(x=x, y=y, lead=lead, follow=follow, market=follow, effort=lead + follow,
                success=success, per_success=(lead + follow) / success)


# ----------------------------------------------------------------- m employers

def many_summary(m):
    """Durations and costs at the m-employer equilibrium of Proposition `prop:many`.

    `core.many_employers` returns the threshold vector indexed 0..m+1 with x_0 = 0 and x_{m+1} = 1,
    so the employers are x[1..m].  The total success probability is recomputed from
    `core.many_payoff_direct`, which reads Pi_j off the definition rather than off the recursion.
    """
    x, pi, total, rho = core.many_employers(m)
    thresholds = [x[j] for j in range(1, m + 1)]
    means = [mu(v) for v in thresholds]
    success = sum(core.many_payoff_direct(x, j) for j in range(1, m + 1))
    return dict(m=m, thresholds=thresholds, means=means, market=means[-1], effort=sum(means),
                success=success, per_success=sum(means) / success, recursion_total=total)


def effort_asymptote(m):
    """The leading term 5m/9 of the total interviewing effort at the m-employer equilibrium.

    With x_j ~ (j/m)^2 (Proposition `prop:asymptotic`), the effort is
    sum_j mu(x_j) ~ m * int_0^1 w^2 (1 + 2 ln(1/w)) dw = m (1/3 + 2/9) = 5m/9.
    """
    return 5.0 * m / 9.0


def per_success_asymptote(m):
    """The leading term 5 m^2 / 36: the effort 5m/9 divided by the total 4/m."""
    return 5.0 * m * m / 36.0


# ----------------------------------------------------------------- simulation, the independent route

def simulate_pair(n, r, s, trials, rng):
    """Play the two rules out on random orders.

    Returns the mean interviews of each, the mean market duration, the fraction of orders in which
    the lower threshold stops no later (which the invariance proposition says is one), and the
    fraction in which the two stop at the same position, which is not negligible: it is the chance
    of no record in [r, s), and it covers both a collision and the case where neither offers.
    """
    tot_r = tot_s = tot_mkt = 0
    ordered = tied = 0
    for _ in range(trials):
        order = rng.permutation(n)
        pr = core.pick_position(order, r)
        ps = core.pick_position(order, s)
        nr = n if pr is None else pr
        ns = n if ps is None else ps
        tot_r += nr
        tot_s += ns
        tot_mkt += max(nr, ns)
        ordered += (nr <= ns)
        tied += (nr == ns)
    return tot_r / trials, tot_s / trials, tot_mkt / trials, ordered / trials, tied / trials


def enumerate_law(n, t):
    """The exact law of N_t over all n! orders, as a dict k -> Fraction, in rational arithmetic."""
    from itertools import permutations
    from collections import Counter
    c = Counter()
    total = 0
    for order in permutations(range(n)):
        total += 1
        p = core.pick_position(order, t)
        c[n if p is None else p] += 1
    return {k: Fraction(c.get(k, 0), total) for k in range(0, n + 1)}


def enumerate_pair(n, r, s):
    """Exact means over all n! orders, in rational arithmetic."""
    from itertools import permutations
    tot_r = Fraction(0)
    tot_s = Fraction(0)
    tot_mkt = Fraction(0)
    count = 0
    for order in permutations(range(n)):
        count += 1
        pr = core.pick_position(order, r)
        ps = core.pick_position(order, s)
        nr = n if pr is None else pr
        ns = n if ps is None else ps
        tot_r += nr
        tot_s += ns
        tot_mkt += max(nr, ns)
    f = Fraction(1, count)
    return tot_r * f, tot_s * f, tot_mkt * f
