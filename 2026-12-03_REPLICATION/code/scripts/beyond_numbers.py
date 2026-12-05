"""The numbers of out/macros/beyond_numbers.tex: the game with conditional rules, the coordination
differences, the follower's edge and the m-employer limits.

Most of these numbers are closed forms (e^{-3/2}, 1/e, the root xi_0 of e^{xi-1} + xi = 5/2 and the
quantities derived from it). The others are computed: the limit of j eps_j, the limit of the
ratio Pi_m / Pi_1, the planner's total at m = 4, and the count of pure equilibria at n = 4 by
enumeration of the normal form (scripts/small_n.py, as in scripts/general_equilibria_n4.py). The
values of the symmetric equilibrium, the coin and the jointly optimal pair are taken from
out/macros/numbers.tex, so that the differences agree with the rounded values the paper prints
beside them.

Run:  python3 scripts/beyond_numbers.py      (writes out/macros/beyond_numbers.tex)
"""
import importlib.util
import math
import os
import re
import sys

from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from secretaries import core, macros                                    # noqa: E402


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + '.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def printed(name):
    with open(os.path.join(macros.MACDIR, 'numbers.tex')) as f:
        m = re.search(r'\\newcommand\{\\%s\}\{([^}]*)\}' % name, f.read())
    return float(m.group(1))


def equilibria_n4():
    """(number of distinct ordered payoff pairs, number of divisions of the largest total) at n = 4."""
    small_n = load('small_n')
    n, denom = 4, 24
    A = small_n.game(n, True)[0]
    best = A.max(axis=0)
    pairs = set()
    k = A.shape[0]
    for a in range(k):
        for b in range(k):
            if A[a, b] == best[b] and A[b, a] == best[a]:
                pairs.add((round(A[a, b] * denom), round(A[b, a] * denom)))
    top = max(x + y for x, y in pairs)
    return len(pairs), sum(1 for x, y in pairs if x + y == top)


def main():
    E = math.e
    x, y = core.nash_pair()[:2]
    lead, follow = math.exp(-1.5), 1.0 / E
    xi0 = brentq(lambda v: math.exp(v - 1.0) + v - 2.5, 1.0, 1.5, xtol=1e-15)
    L0 = 1.0 - math.sqrt(1.0 - 2.0 * (xi0 - 1.0))
    # j eps_j at j = 4000
    J = 4000
    rho = 0.0
    for _ in range(J):
        rho = math.exp(rho - 1.0)
    eps_limit = J * (1.0 - rho)
    # the limit of 100 (Pi_m / Pi_1 - 1); Pi_1 = x_1 = prod rho_i and Pi_m = rho_m (1 - rho_{m-1})^2
    def edge(m):
        r_prev, r, logprod = 0.0, 0.0, 0.0
        for _ in range(m):
            r_prev, r = r, math.exp(r - 1.0)
            logprod += math.log(r)
        return 100.0 * (r * (1.0 - r_prev) ** 2 / math.exp(logprod) - 1.0)
    e5, e6 = edge(10 ** 5), edge(10 ** 6)
    print('100 (Pi_m / Pi_1 - 1): %.4f at m = 1e5, %.4f at m = 1e6' % (e5, e6))
    if round(e5, 1) != round(e6, 1):
        raise SystemExit('the limit of Pi_m / Pi_1 is not settled to one decimal')
    planner = load('planner_profile')
    peak = planner.planner_by_shooting(4)[0]
    n_pairs, n_splits = equilibria_n4()
    coin, mixed, joint = printed('csCoinPayoff'), printed('csMixedA'), printed('csJointCoin')
    rows = [
        ('csFlushGain', macros.fmt(x * math.log(y) ** 2 / 2.0, 4),
         'x*(ln y*)^2/2, the gain from declining a contested leader'),
        ('csUnrLead', macros.fmt(lead, 4), 'e^{-3/2}'),
        ('csUnrFollow', macros.fmt(follow, 4), '1/e'),
        ('csUnrTotal', macros.fmt(lead + follow, 4), 'e^{-3/2} + e^{-1}'),
        ('csUnrLeadLossPct', macros.fmt(100.0 * (1.0 - math.exp(-0.5)), 1),
         '1 - e^{-1/2}, the earlier employer\'s loss against 1/e'),
        ('csUnrEdgePct', macros.fmt(100.0 * (follow - lead) / lead, 1),
         '(1/e - e^{-3/2}) / e^{-3/2}'),
        ('csCaseBsecond', macros.fmt(1.0 / (2.0 * E), 4), '1/(2e), the later employer when he concedes'),
        ('csEpsLimit', macros.fmt(eps_limit, 4), 'j eps_j at j = csEpsLimitJ, against the limit 2'),
        ('csEpsLimitJ', str(J), ''),
        ('csPlannerPeak', macros.fmt(peak, 4), 'the planner\'s total to four decimals from m = 4'),
        ('csCoinOverMixed', macros.fmt(coin - mixed, 4), 'csCoinPayoff - csMixedA'),
        ('csCommitOverCoin', macros.fmt(joint - coin, 4), 'csJointCoin - csCoinPayoff'),
        ('csCoinShareOfJointPct', '%d' % round(100.0 * (coin - mixed) / (joint - mixed)),
         'share of the gain from the jointly optimal pair obtained with the public coin, per cent'),
        ('csEdgeExact', macros.fmt(E + 1.0 / E - 3.0, 4), 'e + 1/e - 3, the follower\'s edge exactly'),
        ('csEdgeLimit', macros.fmt(e6, 1), 'the limit of 100 (Pi_m/Pi_1 - 1)'),
        ('csUnrXiZero', macros.fmt(xi0, 4), 'the root xi_0 of e^{xi-1} + xi = 5/2'),
        ('csUnrLzero', macros.fmt(L0, 4), 'L_0 = 1 - sqrt(1 - 2(xi_0 - 1))'),
        ('csUnrCzero', macros.fmt(math.exp(-L0), 4), 'c_0 = exp(-L_0)'),
        ('csUnrEgal', macros.fmt(math.exp(-xi0), 4), 'e^{-xi_0}, the common payoff at the end of the family'),
        ('csUnrEqualsplit', macros.fmt((lead + follow) / 2.0, 4), '(e^{-3/2} + 1/e)/2'),
        ('csGeneralEqFour', str(n_pairs), 'ordered pure equilibrium payoff pairs at n = 4'),
        ('csGeneralSplitsFour', str(n_splits), 'ways the largest total 17/24 is divided at n = 4'),
    ]
    path = os.path.join(macros.MACDIR, 'beyond_numbers.tex')
    with open(path, 'w') as f:
        f.write('%% Written by code/scripts/beyond_numbers.py. Do not edit: re-run the script.\n')
        for k, v, note in rows:
            line = '\\newcommand{\\%s}{%s}' % (k, v)
            f.write(line + ('%s%% %s' % (' ' * max(1, 40 - len(line)), note) if note else '') + '\n')
    print('wrote %d macros to out/macros/beyond_numbers.tex' % len(rows))
    for k, v, _ in rows:
        print('  \\%s = %s' % (k, v))


if __name__ == '__main__':
    main()
