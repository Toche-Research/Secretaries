"""How slowly m W_m approaches 4 at the m-employer profile.

W_m is the probability that somebody hires the best applicant. It satisfies the recursion
W_{m+1} = rho_{m+1} (W_m + eps_m^2), with eps_m = 1 - rho_m and rho_{m+1} = exp(-eps_m), so it is
computed for every m in one pass. The limit of m W_m is 4, and the error is of order ln(m)/m; the
coefficient (m W_m - 4) m / ln(m) is printed to show that it is still drifting at m = 100,000,
which is why the paper reports m W_m itself at a few values of m rather than a fitted constant.

It also gives the ratio, at m = 50, of the interviews conducted per best applicant found to its
asymptote 5 m^2 / 36, which the duration section quotes to show how slowly that asymptote is reached.

Run:  python3 scripts/many_asymptotics.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import core, duration, macros                                    # noqa: E402

REPORT = {100: 'Hundred', 1000: 'Thousand', 10000: 'TenThousand'}


def main():
    rho_prev, W = 0.0, 0.0
    out = {}
    print('       m     m W_m      (m W_m - 4) m / ln m')
    for m in range(1, 100001):
        rho = math.exp(rho_prev - 1.0)
        W = rho * (W + (1.0 - rho_prev) ** 2)
        rho_prev = rho
        if m in (10, 100, 1000, 5000, 10000, 100000):
            print('  %6d   %.6f   %.4f' % (m, m * W, (m * W - 4.0) * m / math.log(m)))
        if m in REPORT:
            out['csFourLawAt' + REPORT[m]] = macros.fmt(m * W, 3)
        if m == 2:
            # the two sides of the inequality W_m > eps_m^2/(e^{eps_m} - 1) at m = 2
            eps = 1.0 - rho
            out['csWTwoSix'] = macros.fmt(W, 6)
            out['csWcondTwoSix'] = macros.fmt(eps ** 2 / math.expm1(eps), 6)
        if m == 3:
            # the starting values of the induction W_m >= eps_m
            out['csWThreeSix'] = macros.fmt(W, 6)
            out['csEpsThreeSix'] = macros.fmt(1.0 - rho, 6)
        if m in (3, 10):
            # the recursion against the direct sum of the payoffs
            direct = float(sum(core.many_employers(m)[1][1:m + 1]))
            if abs(direct - W) > 1e-12:
                raise SystemExit('the recursion for W_m disagrees with the direct sum at m = %d' % m)
    # the cost per success at m = 50 against its asymptote 5 m^2 / 36
    m = 50
    summ = duration.many_summary(m)
    ratio = summ['per_success'] / duration.per_success_asymptote(m)
    x = core.many_employers(m)[0]
    Cm = sum(x[j] * (1.0 + math.log(1.0 / x[j])) for j in range(1, m + 1))
    Wm = sum((x[j] - x[j - 1]) * math.log(x[j + 1] / x[j]) for j in range(1, m + 1))
    if abs(ratio - (Cm / Wm) / duration.per_success_asymptote(m)) > 1e-9:
        raise SystemExit('the two computations of the cost per success disagree at m = 50')
    print('m = %d: (C_m / W_m) / (5 m^2 / 36) = %.4f' % (m, ratio))
    out['csDurPerSuccessRatio'] = macros.fmt(ratio, 1)
    out['csDurPerSuccessRatioM'] = str(m)
    macros.write_history_many('many_asymptotics', out)


if __name__ == '__main__':
    main()
