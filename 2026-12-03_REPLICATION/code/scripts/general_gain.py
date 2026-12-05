"""Gains from history-dependent rules at the threshold equilibria of the finite game, n = 4..8.

At each equilibrium pair (r, s) of the threshold game, r < s, and for each of the two employers,
the script computes the value of her best rule over every history-dependent rule against the
rival's threshold (secretaries.general.best_general_response, exact dynamic programming) and
subtracts her equilibrium payoff. A positive difference means that the pair is not an equilibrium
once history-dependent rules are permitted. At n = 5 and n = 6 the threshold game has two
equilibrium pairs, and the gains differ across pairs and across employers, so each is reported
with the pair and the employer it belongs to.

Run:  python3 scripts/general_gain.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import finite, general, macros                         # noqa: E402

WORD = {5: 'Five', 6: 'Six'}


def main():
    out = {}
    print('   n   pair (r, s)   employer   equilibrium payoff   best history-dependent rule   gain')
    for n in range(4, 9):
        A = finite.payoff_matrix(n)
        eqs = sorted(e for e in finite.pure_equilibria(n, A) if e[0] < e[1])
        for idx, e in enumerate(eqs):
            r, s = e[0], e[1]
            p_lead, p_follow = float(A[r - 1, s - 1]), float(A[s - 1, r - 1])
            v_lead = general.best_general_response(n, s)[0]
            v_follow = general.best_general_response(n, r)[0]
            for who, p, v in (('leader', p_lead, v_lead), ('follower', p_follow, v_follow)):
                print('  %2d   (%d, %d)        %-8s   %.6f             %.6f                      '
                      '%.6f' % (n, r, s, who, p, v, v - p))
            if n in WORD:
                tag = 'cs' + 'GenGain' + WORD[n] + ('First' if idx == 0 else 'Second')
                out[tag + 'Lead'] = macros.fmt(v_lead - p_lead, 4)
                out[tag + 'Follow'] = macros.fmt(v_follow - p_follow, 4)
                out[tag + 'Pair'] = '(%d,%d)' % (r, s)
    macros.write_history_many('general_gain', out)


if __name__ == '__main__':
    main()
