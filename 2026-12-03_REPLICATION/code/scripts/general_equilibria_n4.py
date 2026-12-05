"""Enumerate the pure Nash equilibria of the unrestricted game at n = 4.

The strategy class is the one of scripts/small_n.py with records_only = True: a rule is a map from
the relative ranking of the applicants interviewed so far to the decision whether to make an offer,
restricted to the nodes at which the current applicant is a relative best, since an offer to any
other applicant cannot win and cannot disturb the rival. At n = 4 there are ten such nodes and
1024 rules.

The point of the computation is the finite-n counterpart of Propositions on the unrestricted game:
the largest equilibrium total is divided in every admissible way, and no employer's payoff exceeds
the value of the one-employer problem.

Run:  python3 scripts/general_equilibria_n4.py
"""
import importlib.util
import os
import sys
from fractions import Fraction

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

spec = importlib.util.spec_from_file_location('small_n', os.path.join(HERE, 'small_n.py'))
small_n = importlib.util.module_from_spec(spec)
spec.loader.exec_module(small_n)


def main():
    n = 4
    denom = 24                                   # n! , so every payoff is a count out of 24
    A, rules, nd, nrules, rule_at = small_n.game(n, True)
    k = A.shape[0]
    best = A.max(axis=0)                         # the best-reply value against each rule
    pairs = {}
    count = 0
    for a in range(k):
        for b in range(k):
            if A[a, b] == best[b] and A[b, a] == best[a]:
                count += 1
                key = (round(A[a, b] * denom), round(A[b, a] * denom))
                pairs[key] = pairs.get(key, 0) + 1
    print('n = %d: %d nodes, %d rules, %d after merging indistinguishable ones'
          % (n, len(nd), nrules, k))
    print('ordered pure equilibria over the merged rules: %d' % count)
    print('distinct ordered payoff pairs: %d' % len(pairs))
    totals = {}
    for (x, y) in pairs:
        totals.setdefault(x + y, []).append((x, y))
    for t in sorted(totals, reverse=True):
        print('  total %s = %-6s divided %d ways: %s'
              % ('%d/%d' % (t, denom), Fraction(t, denom), len(totals[t]),
                 ' '.join('(%d,%d)' % p for p in sorted(totals[t]))))
    lo = min(min(p) for p in pairs)
    hi = max(max(p) for p in pairs)
    print('every equilibrium payoff lies in [%s, %s]' % (Fraction(lo, denom), Fraction(hi, denom)))
    print('the one-employer value at n = %d is %s' % (n, Fraction(round(A.max() * denom), denom)))
    top = max(totals)
    print('the maximal total %s is divided in all %d admissible ways: %s'
          % (Fraction(top, denom), len(totals[top]), top - 2 * lo + 1 == len(totals[top])))


if __name__ == '__main__':
    main()
