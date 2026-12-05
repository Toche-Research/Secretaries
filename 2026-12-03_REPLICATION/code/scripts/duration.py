"""How long the search takes: every number the duration section quotes.

Five blocks, in the order the section uses them.

  1. The stopping time of one threshold rule, checked three ways: the closed form, the mass
     function summed term by term, and exhaustive enumeration of all n! orders in exact rational
     arithmetic.
  2. The lone searcher, where the mean and the median coincide at 2/e and the interviewing cost
     per success is exactly two.
  3. Two employers: the equilibrium pair, the jointly optimal pair, and the symmetric mixed
     equilibrium, each with its own durations, its total effort and its cost per success. The
     equilibrium cost has a closed form in e, which is checked against the computed value.
  4. m employers: the table, and the two asymptotes 5m/9 and 5m^2/36.
  5. Finite n, to show how fast the limit is approached.

Run:  python3 scripts/duration.py
"""
import math
import os
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import core, duration, finite, macros, mixed          # noqa: E402

SEED = 20261108
TRIALS = 200000
TABLE_M = [1, 2, 3, 4, 5, 10, 20, 50]


def pct(new, old):
    """The percentage by which new exceeds old."""
    return 100.0 * (new / old - 1.0)


def block1_checks():
    """The stopping law, three independent routes."""
    print('1. The stopping law')
    for n in (5, 10, 60, 300):
        for t in range(1, n + 1):
            a = duration.mean_interviews(n, t)
            b = duration.mean_interviews_by_sum(n, t)
            if abs(a - b) > 1e-9 * max(1.0, abs(a)):
                raise AssertionError('closed form and sum disagree at (n,t)=(%d,%d)' % (n, t))
    print('   closed form = term-by-term sum, every threshold, n up to 300')

    for n in (5, 6, 7):
        for r in range(1, n):
            for s in range(r + 1, n + 1):
                er, es, emkt = duration.enumerate_pair(n, r, s)
                fr = duration.mean_interviews(n, r, exact=True)
                fs = duration.mean_interviews(n, s, exact=True)
                # the market's duration is the higher threshold's, which is the content of
                # the invariance proposition and not a restatement of the line above
                if not (er == fr and es == fs and emkt == fs):
                    raise AssertionError('enumeration disagrees at (n,r,s)=(%d,%d,%d)' % (n, r, s))
    print('   means and market duration: exact over all n! orders, every pair, n = 5, 6, 7')

    # The whole law, not only its mean: the survival function, the mass function (including the
    # atom at n, which carries the no-offer mass) and the lower median, against the empirical law
    # over all n! orders.
    for n in (5, 6, 7):
        for t in range(1, n + 1):
            emp = duration.enumerate_law(n, t)
            for k in range(0, n + 1):
                tail = sum(emp[j] for j in range(k + 1, n + 1))
                if tail != Fraction(duration.survival(n, t, k)).limit_denominator(10 ** 9):
                    raise AssertionError('survival wrong at (n,t,k)=(%d,%d,%d): %s vs %s'
                                         % (n, t, k, tail, duration.survival(n, t, k)))
            for k in range(1, n + 1):
                if abs(float(emp[k]) - duration.pmf(n, t, k)) > 1e-12:
                    raise AssertionError('mass function wrong at (n,t,k)=(%d,%d,%d): %s vs %s'
                                         % (n, t, k, emp[k], duration.pmf(n, t, k)))
            med = duration.median_interviews(n, t)
            lo = sum(emp[j] for j in range(1, med + 1))
            hi = sum(emp[j] for j in range(med, n + 1))
            if not (lo >= Fraction(1, 2) and hi >= Fraction(1, 2)):
                raise AssertionError('the median is not a median at (n,t)=(%d,%d)' % (n, t))
            if med > 1 and sum(emp[j] for j in range(1, med)) >= Fraction(1, 2):
                raise AssertionError('the median is not the LOWER one at (n,t)=(%d,%d)' % (n, t))
    print('   survival, mass function and lower median: exact over all n! orders, n = 5, 6, 7')

    rng = np.random.default_rng(SEED)
    x, y, _, _ = core.nash_pair()
    n = 400
    r, s = max(2, round(x * n)), max(3, round(y * n))
    mr, ms, mkt, frac, tie = duration.simulate_pair(n, r, s, 40000, rng)
    if frac != 1.0:
        raise AssertionError('the lower threshold stopped later in some order')
    for got, want, what in ((mr, duration.mean_interviews(n, r), 'leader'),
                            (ms, duration.mean_interviews(n, s), 'follower'),
                            (mkt, duration.mean_interviews(n, s), 'market')):
        if abs(got - want) > 0.02 * n:
            raise AssertionError('simulation disagrees for the %s: %.3f vs %.3f' % (what, got, want))
    print('   simulation at n = 400 agrees; the lower threshold never stopped later, and the two')
    print('   stopped at the same position in %.4f of orders (closed form %.4f)'
          % (tie, (r - 1) / (s - 1)))
    if abs(tie - (r - 1) / (s - 1)) > 0.01:
        raise AssertionError('the tie frequency does not match (r-1)/(s-1)')
    return dict(csDurEnumMaxN='7', csDurSimN='400', csDurSimTrials='40{,}000',
                csDurTieFreq=macros.fmt(tie))


def block2_lone():
    """The lone searcher."""
    print('\n2. One employer')
    lone = duration.lone_searcher()
    if abs(lone['mean'] - 2.0 / math.e) > 1e-12:
        raise AssertionError('mu(1/e) is not 2/e')
    if abs(lone['mean'] - lone['median']) > 1e-12:
        raise AssertionError('at 1/e the mean and the median should coincide')
    if abs(lone['per_success'] - 2.0) > 1e-12:
        raise AssertionError('the lone cost per success is not exactly two')
    print('   mean = median = 2/e = %.6f, cost per success = %.1f' % (lone['mean'], 2.0))
    return lone, dict(
        csDurLone=macros.fmt(lone['mean']),
        csDurLoneExhaust=macros.fmt(1.0 / math.e),
        csDurLoneExhaustPct=macros.fmt(100.0 / math.e, 1),
        csDurPerLone='2',
    )


def block3_two(lone):
    """Two employers, under the three arrangements the paper distinguishes."""
    print('\n3. Two employers')
    x, y, _, _ = core.nash_pair()
    nash = duration.pair_summary(x, y)
    closed = (2 * math.e + 2 - 1 / math.e) / (math.e - 1 + 1 / math.e)
    if abs(nash['per_success'] - closed) > 1e-12:
        raise AssertionError('the closed form for the equilibrium cost does not match')
    print('   equilibrium: lead %.4f, follow %.4f, effort %.4f, success %.4f, per success %.4f'
          % (nash['lead'], nash['follow'], nash['effort'], nash['success'], nash['per_success']))
    print('   and (2e+2-1/e)/(e-1+1/e) = %.10f' % closed)

    jx, jy = core.joint_optimum()[:2]
    joint = duration.pair_summary(jx, jy)
    print('   jointly optimal pair: effort %.4f, success %.4f, per success %.4f'
          % (joint['effort'], joint['success'], joint['per_success']))

    res = mixed.solve()
    z, F, f = res['z'], res['F'], res['f']
    mz = np.array([duration.mu(v) for v in z])
    own = float(np.trapezoid(mz * f, z))
    market = float(np.trapezoid(mz * 2.0 * F * f, z))
    value = res['a']
    mixed_per = 2.0 * own / (2.0 * value)
    for name, got in (('F', float(np.trapezoid(f, z))), ('F^2', float(np.trapezoid(2 * F * f, z)))):
        if abs(got - 1.0) > 1e-6:
            raise AssertionError('%s does not integrate to one: %.8f' % (name, got))
    print('   mixed equilibrium: own %.4f, market %.4f, effort %.4f, per success %.4f'
          % (own, market, 2 * own, mixed_per))
    if not (lone['per_success'] < joint['per_success'] < nash['per_success'] < mixed_per):
        raise AssertionError('the ordering of the four costs per success is not as the section says')
    print('   ordering 2 < %.3f < %.3f < %.3f holds'
          % (joint['per_success'], nash['per_success'], mixed_per))

    return nash, joint, dict(
        csDurLead=macros.fmt(nash['lead']),
        csDurFollow=macros.fmt(nash['follow']),
        csDurMarket=macros.fmt(nash['market']),
        csDurEffort=macros.fmt(nash['effort']),
        csDurPerNash=macros.fmt(nash['per_success']),
        csDurPerNashRisePct=macros.fmt(pct(nash['per_success'], lone['per_success']), 0),
        csDurMarketRisePct=macros.fmt(pct(nash['market'], lone['mean']), 0),
        csDurEffortRisePct=macros.fmt(pct(nash['effort'], lone['mean']), 0),
        csDurSuccessRisePct=macros.fmt(pct(nash['success'], lone['success']), 0),
        csDurNoOfferLead=macros.fmt(x),
        csDurNoOfferFollow=macros.fmt(y),
        csDurNoOfferFollowPct=macros.fmt(100 * y, 0),
        csDurJointEffort=macros.fmt(joint['effort']),
        csDurJointMarket=macros.fmt(joint['market']),
        csDurPerJoint=macros.fmt(joint['per_success']),
        csDurMixedOwn=macros.fmt(own),
        csDurMixedMarket=macros.fmt(market),
        csDurMixedEffort=macros.fmt(2 * own),
        csDurPerMixed=macros.fmt(mixed_per),
        csDurPerMixedRatio=macros.fmt(mixed_per / 2.0, 2),
    )


def block4_many():
    """m employers: the table and the two asymptotes."""
    print('\n4. m employers')
    rows = [duration.many_summary(m) for m in TABLE_M]
    for q in rows:
        print('   m=%3d  market %.4f  effort %8.4f  success %.6f  per success %10.3f'
              % (q['m'], q['market'], q['effort'], q['success'], q['per_success']))
    big = [duration.many_summary(m) for m in (200, 500, 2000, 5000)]
    ratios = [q['effort'] / q['m'] for q in big]
    if abs(ratios[-1] - 5.0 / 9.0) > 2e-3:
        raise AssertionError('effort per employer does not approach 5/9: %.6f' % ratios[-1])
    pr = [q['per_success'] / duration.per_success_asymptote(q['m']) for q in big]
    if abs(pr[-1] - 1.0) > 2e-2:
        raise AssertionError('the cost per success does not approach 5m^2/36: ratio %.4f' % pr[-1])
    print('   effort/m -> 5/9: %.6f at m = 5000 against %.6f' % (ratios[-1], 5.0 / 9.0))
    print('   (cost per success)/(5m^2/36) -> 1: %.4f at m = 5000' % pr[-1])

    # The step the proof turns on: the first delta*m employers contribute at most
    # delta*m*mu(x_{floor(delta m)}), which is o(m) uniformly in m as delta falls. Without it the
    # proof would be substituting a pointwise asymptotic into a sum.
    print('   the head bound of the proof, head <= delta m mu(x_{delta m}):')
    for m in (500, 2000, 10000):
        xs = duration.many_summary(m)['thresholds']
        for delta in (0.2, 0.05, 0.01):
            k = max(1, int(delta * m))
            head = sum(duration.mu(x) for x in xs[:k])
            bound = k * duration.mu(xs[k - 1])
            if head > bound + 1e-9:
                raise AssertionError('the head bound fails at m=%d delta=%g' % (m, delta))
            print('      m=%5d delta=%.2f  head %9.4f  bound %9.4f  head/m %.5f'
                  % (m, delta, head, bound, head / m))

    lines = ['% Generated by code/scripts/duration.py. Do not edit.',
             r'\begin{tblr}{colspec={rrrrr},row{1}={font=\bfseries}}',
             r'\toprule',
             r'$m$ & market duration & total interviews & $W_m$ & interviews per success \\',
             r'\midrule']
    for q in rows:
        lines.append('%d & %.4f & %.4f & %.4f & %.2f \\\\'
                     % (q['m'], q['market'], q['effort'], q['success'], q['per_success']))
    lines += [r'\bottomrule', r'\end{tblr}']
    path = os.path.join(macros.OUT, 'tables', 'tbl_duration.tex')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('   wrote %s' % os.path.relpath(path, os.path.dirname(macros.OUT)))

    by_m = {q['m']: q for q in rows}
    return dict(
        csDurManyThree=macros.fmt(by_m[3]['per_success'], 2),
        csDurManyFour=macros.fmt(by_m[4]['per_success'], 2),
        csDurManyTen=macros.fmt(by_m[10]['per_success'], 1),
        csDurManyTenEffort=macros.fmt(by_m[10]['effort'], 2),
        csDurManyFiftyMarket=macros.fmt(by_m[50]['market']),
        csDurEffortSlope=macros.fmt(5.0 / 9.0),
        csDurEffortSlopeCheck=macros.fmt(ratios[-1]),
        csDurAsympM='5000',
    )


def block5_finite(nash):
    """Finite n, at the finite game's own equilibrium rather than at the rounded limit.

    The equilibrium pair is recomputed here from the exact integer payoff matrix, by the same
    routine Section 2 uses, because the rounded continuous pair is not in general an equilibrium of
    the finite game: at n = 100 rounding gives (20, 53) and the equilibrium is (20, 54).
    """
    print('\n5. Finite n')
    out = {}
    eff = None
    for n in (100, 1000):
        eqs = [e for e in finite.pure_equilibria(n) if e[0] < e[1]]
        if not eqs:
            raise AssertionError('no ordered pure equilibrium at n = %d' % n)
        r, s = int(eqs[0][0]), int(eqs[0][1])
        lead = duration.mean_interviews(n, r) / n
        foll = duration.mean_interviews(n, s) / n
        eff = lead + foll
        print('   n=%5d  equilibrium (r,s)=(%3d,%3d)%s  lead %.4f  follow %.4f  effort %.4f'
              % (n, r, s, ('' if len(eqs) == 1 else ' [%d equilibria]' % len(eqs)),
                 lead, foll, eff))
        if n == 100:
            out.update(csDurFinLead=macros.fmt(lead), csDurFinFollow=macros.fmt(foll),
                       csDurFinEffort=macros.fmt(eff),
                       csDurFinR='%d' % r, csDurFinS='%d' % s,
                       )
        else:
            out.update(csDurFinThouR='%d' % r, csDurFinThouS='%d' % s,
                       csDurFinThouEffort=macros.fmt(eff))
    gap = abs(eff - nash['effort']) / nash['effort']
    print('   relative gap to the limit at n = 1000: %.4f per cent' % (100 * gap))
    out['csDurFinGapPct'] = macros.fmt(100 * gap, 2)
    return out


def main():
    numbers = {}
    numbers.update(block1_checks())
    lone, d2 = block2_lone()
    numbers.update(d2)
    nash, joint, d3 = block3_two(lone)
    numbers.update(d3)
    numbers.update(block4_many())
    numbers.update(block5_finite(nash))
    macros.write_part('duration', numbers)


if __name__ == '__main__':
    main()
