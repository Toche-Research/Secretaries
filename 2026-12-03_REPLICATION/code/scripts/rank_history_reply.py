"""The best reply to the symmetric equilibrium in randomized thresholds, over rules that use the
history of relative ranks.

The rival draws a threshold T from the equilibrium distribution F of the threshold game and plays
the threshold rule T. Her offers are hidden, so the employer learns nothing about T as the sequence
unfolds, and her information is the history of relative ranks alone. At a candidate at position k
whose predecessor (the previous candidate) is at position v, with v = 0 if there is none, the rival
makes an offer exactly when v < T <= k (Lemma 1 of the paper), so an offer by the employer wins
with probability

    S(k, v) = (k/n) * (1 - (F_k - F_v)),        F_k = P(T <= k) = F(k/n),

k/n being the probability that a candidate at k is the best applicant. If the employer declines,
the next candidate is at j > k with probability k/(j(j-1)) and has predecessor k, so the value of
declining depends on k alone:

    C(k) = sum_{j>k} k/(j(j-1)) max( S(j, k), C(j) ),        C(n) = 0.

The value of the best rule is max(S(1, 0), C(1)). The recursion is exact for the finite game with
the rival's threshold drawn from F on the grid k/n, and it ranges over every rule measurable with
respect to the history of relative ranks: the pair (k, v) is all of the history that matters,
because the later candidates are independent of the earlier ones given k, and T is independent of
the sequence.

The best threshold rule against the same rival is computed from the same S: the threshold z stops
at the first candidate at k >= z, which has probability (z-1)/(k(k-1)), and the predecessor is
then uniform on 1, ..., z-1.

Check of the method. With T fixed at a single threshold s, the recursion must return the value of
secretaries.general.best_general_response(n, s), which is a separate implementation on the state
(position, position of the last record), and for large n it must approach the continuous value
y exp((ln y)^2/2 - 1) of the paper's equation for the best reply to the threshold rule y.

A second calculation, reported on the screen only, lets the employer see the rival's offers as
well, so that she updates her belief about T.

Run:  python3 scripts/rank_history_reply.py
"""
import math
import os
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import expi

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import general, macros                                 # noqa: E402

NS = (250, 500, 1000, 2000, 4000, 8000)


def equilibrium_constants():
    """alpha, beta, a, b of the symmetric equilibrium, from the two equations of the paper."""
    def second(beta):
        alpha = beta - 2.0 * math.log(beta - 1.0)
        return (math.log(alpha / beta) - math.exp(-alpha) * (expi(alpha) - expi(beta))
                - (beta - 1.0))
    beta = brentq(second, 1.0 + 1e-9, 2.0 - 1e-9, xtol=1e-15, rtol=1e-15)
    alpha = beta - 2.0 * math.log(beta - 1.0)
    return alpha, beta, math.exp(1.0 - alpha), math.exp(1.0 - beta)


def equilibrium_cdf(z, alpha, a, b):
    """F(z) in closed form: the integral of (1 + s - e^{s-alpha})/s^2 from t = 1 - ln z to alpha."""
    z = np.asarray(z, dtype=float)
    t = 1.0 - np.log(np.clip(z, a, b))

    def anti(s):
        return (np.exp(s - alpha) - 1.0) / s + np.log(s) - math.exp(-alpha) * expi(s)
    return np.clip(anti(alpha) - anti(t), 0.0, 1.0)


def best_rank_history_reply(n, Fk):
    """Value of the best rule on the rank history, the rival's offers hidden. Fk[k] = P(T <= k)."""
    C = np.zeros(n + 1)
    for k in range(n - 1, 0, -1):
        j = np.arange(k + 1, n + 1)
        stop = (j / n) * (1.0 - (Fk[j] - Fk[k]))
        C[k] = np.sum(k / (j * (j - 1.0)) * np.maximum(stop, C[j]))
    first = (1.0 / n) * (1.0 - (Fk[1] - Fk[0]))
    return max(first, C[1]), C


def best_threshold_reply(n, Fk):
    """(value, threshold) of the best threshold rule against the same rival."""
    k = np.arange(1, n + 1)
    best, arg = (1.0 / n) * (1.0 - Fk[1]), 1                 # threshold 1 takes applicant 1
    cumF = np.cumsum(Fk)                                     # cumF[v] = F_0 + ... + F_v
    # tail[z] = sum_{k>=z} (1/(k-1)) (1 - F_k) / n  and  tail1[z] = sum_{k>=z} 1/(n (k-1)), k >= 2
    w = np.zeros(n + 2)
    w1 = np.zeros(n + 2)
    w[2:n + 1] = (1.0 - Fk[2:n + 1]) / (n * (k[1:] - 1.0))
    w1[2:n + 1] = 1.0 / (n * (k[1:] - 1.0))
    tail = np.cumsum(w[::-1])[::-1]
    tail1 = np.cumsum(w1[::-1])[::-1]
    for z in range(2, n + 1):
        mean_Fv = (cumF[z - 1] - Fk[0]) / (z - 1)            # mean of F_v over v = 1..z-1
        val = (z - 1) * (tail[z] + mean_Fv * tail1[z])
        if val > best:
            best, arg = val, z
    return best, arg


def best_reply_offers_seen(n, Fk):
    """Value of the best rule when the employer also sees the rival's offers."""
    alone = np.zeros(n + 1)                                  # rival has made her offer
    for k in range(n - 1, 0, -1):
        j = np.arange(k + 1, n + 1)
        alone[k] = np.sum(k / (j * (j - 1.0)) * np.maximum(j / n, alone[j]))
    U = np.zeros(n + 1)                                      # rival has made no offer through k
    for k in range(n - 1, 0, -1):
        if Fk[k] >= 1.0:
            continue
        j = np.arange(k + 1, n + 1)
        q = (Fk[j] - Fk[k]) / (1.0 - Fk[k])
        cont = q * alone[j] + (1.0 - q) * U[j]
        U[k] = np.sum(k / (j * (j - 1.0)) * np.maximum((j / n) * (1.0 - q), cont))
    q1 = Fk[1] - Fk[0]
    return max((1.0 / n) * (1.0 - q1), q1 * alone[1] + (1.0 - q1) * U[1])


def main():
    alpha, beta, a, b = equilibrium_constants()
    print('symmetric equilibrium in randomized thresholds: alpha = %.6f, beta = %.6f, '
          'a = %.6f, b = %.6f' % (alpha, beta, a, b))
    print('the equilibrium payoff in the threshold game is a = %.4f' % a)

    # --- check of the method against a pure rival ----------------------------------------
    print()
    print('check against a rival at a fixed threshold s (the follower\'s, s = round(y* n)):')
    print('     n     s   this recursion   general.py     difference   continuous value')
    y = math.exp(1.0 / math.e - 1.0)
    cont = y * math.exp(math.log(y) ** 2 / 2.0 - 1.0)
    worst = 0.0
    check = {}
    for n in (20, 50, 100, 300):
        s = int(round(y * n))
        Fk = (np.arange(n + 1) >= s).astype(float)
        v, _ = best_rank_history_reply(n, Fk)
        g, _, _ = general.best_general_response(n, s)
        worst = max(worst, abs(v - g))
        check[n] = v
        print('  %4d  %4d   %.10f     %.10f   %.1e      %.6f' % (n, s, v, g, abs(v - g), cont))
    for n in (2000, 8000):
        s = int(round(y * n))
        Fk = (np.arange(n + 1) >= s).astype(float)
        v, _ = best_rank_history_reply(n, Fk)
        check[n] = v
        print('  %4d  %4d   %.10f     (not run)                   %.6f' % (n, s, v, cont))
    if worst > 1e-12:
        raise SystemExit('the recursion disagrees with secretaries/general.py')
    n = 8000
    for lab, t in (('the follower\'s threshold y*', y), ('the leader\'s threshold x*', y / math.e)):
        s = int(round(t * n))
        Fk = (np.arange(n + 1) >= s).astype(float)
        v, _ = best_rank_history_reply(n, Fk)
        vt, zt = best_threshold_reply(n, Fk)
        print('  n = %d, rival at %s: best rule on the rank history %.4f, best threshold rule '
              '%.4f (at %.4f)' % (n, lab, v, vt, zt / n))

    # --- the best reply to the equilibrium distribution -----------------------------------
    print()
    print('against the equilibrium distribution F, T drawn on the grid k/n:')
    print('      n   best threshold rule (at z/n)   best rule on the rank history   gain, per cent'
          '   offers seen')
    rows = {}
    for n in NS:
        Fk = equilibrium_cdf(np.arange(n + 1) / n, alpha, a, b)
        Fk[0], Fk[n] = 0.0, 1.0
        vt, zt = best_threshold_reply(n, Fk)
        vh, _ = best_rank_history_reply(n, Fk)
        vo = best_reply_offers_seen(n, Fk)
        rows[n] = (vt, vh, vo)
        print('  %5d   %.6f (%.4f)              %.6f                        %5.1f           %.6f'
              % (n, vt, zt / n, vh, 100.0 * (vh / vt - 1.0), vo))
    # the differences between successive n halve as n doubles; one more halving bounds the limit
    vh_last, vh_prev = rows[NS[-1]][1], rows[NS[-2]][1]
    extrap = vh_last + (vh_last - vh_prev)
    print('  first-order extrapolation in 1/n of the last two rows: %.6f' % extrap)
    if abs(extrap - vh_last) > 5e-4:
        raise SystemExit('the value at the largest n is not settled to three decimals')

    nbig = NS[-1]
    vt, vh, vo = rows[nbig]
    # the public coin against the symmetric equilibrium, both in the threshold game
    xs = y / math.e
    coin = 0.5 * (xs - (y - xs) * math.log(y))
    print('public coin %.4f against %.4f with no coordination: %.0f per cent more'
          % (coin, a, 100.0 * (coin / a - 1.0)))
    out = {
        'csRankReplyValue': macros.fmt(vh, 3),
        'csRankReplyThreshold': macros.fmt(vt, 4),
        'csRankReplyGainPct': '%.0f' % (100.0 * (vh / a - 1.0)),
        'csRankReplyN': str(nbig),
        'csRankReplyNMin': str(NS[0]),
        'csRankReplyValueMid': macros.fmt(rows[1000][1], 3),
        'csCoinOverMixedPct': '%.0f' % (100.0 * (coin / a - 1.0)),
        'csRankReplyCheckN': '300',
        'csRankReplyCheck': macros.fmt(check[300], 4),
        'csRankReplyCheckLimit': macros.fmt(cont, 4),
    }
    macros.write_history_many('rank_history', out)


if __name__ == '__main__':
    main()
