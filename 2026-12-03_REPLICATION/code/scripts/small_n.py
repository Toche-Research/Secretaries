"""Task 5: small n by enumeration, over all deterministic stopping rules rather than only the
threshold rules.

A deterministic rule is a decision, stop or continue, at every history the employer can reach: a
history after i candidates is the relative ranking of the first i. At n = 2 and n = 3 every such
rule is enumerated (2^3 and 2^9 of them). At n = 4 there would be 2^33, so the enumeration is
restricted to rules that stop only at a relative best, which costs nothing: stopping on a candidate
who is not the best of those seen so far cannot win, since the candidate is not the overall best,
and cannot hurt the opponent, since only a collision on the overall best matters; it merely retires
the employer. The n = 3 case is done both ways and the two give the same game, which is the check
on that reduction.

The resulting symmetric game is solved exactly: duplicate strategies are merged, then every support
is enumerated and the equal-payoff system solved, so the equilibria are not found by iteration.

Run:  python3 scripts/small_n.py
"""
import os
import sys
from fractions import Fraction
from itertools import permutations, product

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import core, macros                                   # noqa: E402


def ranks(prefix):
    """The relative ranking of a prefix, as a tuple of 0-based ranks."""
    order = sorted(range(len(prefix)), key=lambda i: prefix[i])
    out = [0] * len(prefix)
    for r, i in enumerate(order):
        out[i] = r
    return tuple(out)


def nodes(n, records_only):
    """The decision nodes: (i, relative ranking of the first i)."""
    out = []
    for i in range(1, n + 1):
        seen = set()
        for p in permutations(range(n), i):
            pat = ranks(p)
            if pat in seen:
                continue
            seen.add(pat)
            if records_only and pat[-1] != i - 1:
                continue                      # the last candidate is not a relative best
            out.append((i, pat))
    return sorted(out)


def pick(order, rule, node_index, records_only):
    """The position the rule stops at on this order, or None."""
    n = len(order)
    for i in range(1, n + 1):
        pat = ranks(order[:i])
        if records_only and pat[-1] != i - 1:
            continue
        if rule[node_index[(i, pat)]]:
            return i
    return None


def game(n, records_only):
    """The exact symmetric payoff matrix over all rules, as Fractions, with duplicates merged."""
    nd = nodes(n, records_only)
    node_index = {k: i for i, k in enumerate(nd)}
    rules = list(product([0, 1], repeat=len(nd)))
    orders = list(permutations(range(n)))
    picks = np.empty((len(rules), len(orders)), dtype=np.int16)
    for a, rule in enumerate(rules):
        for b, order in enumerate(orders):
            p = pick(order, rule, node_index, records_only)
            picks[a, b] = -1 if p is None else p
    best = np.array([order.index(n - 1) + 1 for order in orders], dtype=np.int16)
    hit = picks == best[None, :]
    N = len(orders)
    A = np.zeros((len(rules), len(rules)))
    for a in range(len(rules)):
        A[a] = (hit[a][None, :] & ~hit).sum(axis=1) / N
    # merge strategies that are indistinguishable in both roles
    keep, seen = [], {}
    for a in range(len(rules)):
        key = (tuple(np.round(A[a], 12)), tuple(np.round(A[:, a], 12)))
        if key in seen:
            continue
        seen[key] = a
        keep.append(a)
    A2 = A[np.ix_(keep, keep)]
    where = {}                       # original rule index -> its index in the merged game
    for a in range(len(rules)):
        key = (tuple(np.round(A[a], 12)), tuple(np.round(A[:, a], 12)))
        where[a] = keep.index(seen[key])
    rule_at = {rules[a]: where[a] for a in range(len(rules))}
    return A2, [rules[a] for a in keep], nd, len(rules), rule_at


def describe(rule, nd):
    """A rule as the list of nodes at which it stops."""
    return '+'.join('%d%s' % (i, ''.join(str(c + 1) for c in pat))
                    for (i, pat), bit in zip(nd, rule) if bit) or 'never stops'


def threshold_rule(n, t, nd, records_only):
    """The bit vector of the threshold rule t among the enumerated nodes."""
    return tuple(1 if (i >= t and pat[-1] == i - 1) else 0 for (i, pat) in nd)


def main():
    out = {}
    for n in (2, 3, 4):
        modes = [(True, 'stopping only at a relative best')]
        if n <= 3:
            modes.append((False, 'every deterministic rule'))
        for records_only, label in modes:
            A, rules, nd, nrules, rule_at = game(n, records_only)
            print()
            print('n = %d, %s: %d rules, %d distinct after merging'
                  % (n, label, nrules, len(rules)))
            if len(rules) <= 12:
                eqs = core.symmetric_support_enumeration(A, max_support=len(rules))
            else:
                # 157 strategies at n = 4 put every support of interest out of reach, so strictly
                # dominated strategies go first: a strategy a rival strategy beats against every
                # opponent is played with probability zero in every equilibrium, and removing it
                # removes a column as well. Seven strategies survive, and their supports are then
                # enumerated exactly. Replicator dynamics was tried first and converged to a rest
                # point that is not an equilibrium, which is why the answer is not taken from it.
                alive = list(range(len(rules)))
                changed = True
                while changed:
                    changed = False
                    for i in list(alive):
                        for j in alive:
                            if i == j:
                                continue
                            if (np.all(A[j][alive] >= A[i][alive] - 1e-12)
                                    and np.any(A[j][alive] > A[i][alive] + 1e-12)):
                                alive.remove(i)
                                changed = True
                                break
                        if changed:
                            break
                print('  iterated strict dominance leaves %d of %d strategies'
                      % (len(alive), len(rules)))
                B = A[np.ix_(alive, alive)]
                eqs = []
                for k in range(1, 6):
                    eqs = core.symmetric_support_enumeration(B, max_support=k)
                    if eqs:
                        break
                lifted = []
                for p, v in eqs:
                    full = np.zeros(len(rules))
                    full[alive] = p
                    v2, gain, spread, supp, _ = core.eq_check(A, full, tol=1e-10)
                    print('  checked in the full game: value %.8f, max gain from deviating %.1e, '
                          'payoff spread on the support %.1e' % (v2, gain, spread))
                    lifted.append((full, v2))
                eqs = lifted
            vals = sorted({round(v, 12) for _, v in eqs})
            print('  symmetric equilibria found: %d, values %s'
                  % (len(eqs), ', '.join('%.6f = %s' % (v, Fraction(v).limit_denominator(100000))
                                         for v in vals)))
            for p, v in eqs:
                supp = np.where(p > 1e-10)[0]
                print('    value %.6f  on %s' % (v, ', '.join(
                    '%s w.p. %s' % (describe(rules[i], nd), Fraction(p[i]).limit_denominator(1000))
                    for i in supp)))
            # pure equilibria, which are the asymmetric ones
            pure = []
            for i in range(len(rules)):
                for j in range(len(rules)):
                    if A[i, j] >= A[:, j].max() - 1e-12 and A[j, i] >= A[:, i].max() - 1e-12:
                        pure.append((i, j))
            print('  pure equilibria: %d' % len(pure))
            for i, j in pure[:6]:
                print('    (%s | %s) paying (%.6f, %.6f)'
                      % (describe(rules[i], nd), describe(rules[j], nd), A[i, j], A[j, i]))
            if records_only:
                # are threshold rules enough? compare the best reply within and across classes
                tr = []
                for t in range(1, n + 1):
                    bits = threshold_rule(n, t, nd, records_only)
                    if bits in rule_at:
                        tr.append((t, rule_at[bits]))
                print('  threshold rules present as strategies %s'
                      % ', '.join('t=%d -> %d' % (t, i) for t, i in tr))
                tri = [i for _, i in tr]
                print('  threshold rules occupy %d of the %d distinct strategies'
                      % (len(set(tri)), len(rules)))
                gaps = []
                for j in range(len(rules)):
                    bestall = A[:, j].max()
                    bestthr = A[tri, j].max()
                    gaps.append(bestall - bestthr)
                print('  worst loss from restricting a best reply to threshold rules: %.6f'
                      % max(gaps))
                tri = sorted(set(tri))
                eqs_thr = core.symmetric_support_enumeration(
                    A[np.ix_(tri, tri)], max_support=len(tri))
                print('  within the threshold class alone, symmetric equilibrium values: %s'
                      % ', '.join('%.6f = %s' % (v, Fraction(v).limit_denominator(100000))
                                  for _, v in eqs_thr))
                if eqs_thr:
                    out['csThrOnly%d' % n] = macros.fmt(max(v for _, v in eqs_thr), 4)
                if n == 2:
                    out['csSmallTwo'] = macros.fmt(vals[0], 4)
                    out['csSmallTwoFrac'] = str(Fraction(vals[0]).limit_denominator(100))
                if n == 3:
                    out['csSmallThree'] = macros.fmt(max(vals), 4)
                    out['csSmallThreeFrac'] = str(Fraction(max(vals)).limit_denominator(10000))
                    out['csSmallThreeRules'] = str(len(rules))
                if n == 4:
                    out['csSmallFour'] = macros.fmt(max(vals), 4)
                    out['csSmallFourFrac'] = str(Fraction(max(vals)).limit_denominator(100000))
                    out['csSmallFourRules'] = str(len(rules))
                    out['csSmallFourThresholdGap'] = macros.fmt(max(gaps), 4)
    macros.write_part('small_n', out)


if __name__ == '__main__':
    main()
