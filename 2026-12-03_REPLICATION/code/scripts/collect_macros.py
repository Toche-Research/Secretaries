"""Assemble out/macros/numbers.tex from the parts the other scripts wrote.

Every macro name begins with cs. A name defined twice with different values is an error rather
than a silent overwrite: two scripts disagreeing about a number the note quotes is exactly the
thing this file exists to catch.

Run:  python3 scripts/collect_macros.py
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import macros                                         # noqa: E402

REQUIRED = """csNashLeadThreshold csNashFollowThreshold csNashLead csNashFollow csNashTotal
csNashCollision csFollowerEdgePct csTailPct csJointX csJointY csJointTotal csJointLead
csJointFollow csJointCollision csJointGainPct csJointCoin csDevLead csDevLeadPay csDevFollow
csDevFollowPay csDevSum csDevSumGapPct csCoinPayoff csNaiveAtX csNaiveAtY csMixedA csMixedB
csMixedTotal csMixedRatioPct csWone csWtwo csWthree csWfour csTwoOverOnePct csEdgeTen
csEdgeLimitRatio csEdgeStartN csGeneralN csConvTotalTen csFiniteNMax csFiniteNErrPct
csFiniteNGood csRoleL csRoleS csRoleT csPlannerGainTen csCongestionTen csCoinTieX csCoinTieY
csCoinTieLead csCoinTieFollow csCoinTieTotal csCoinTieEdgePct""".split()


UNITS = ['Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine', 'Ten',
         'Eleven', 'Twelve', 'Thirteen', 'Fourteen', 'Fifteen', 'Sixteen', 'Seventeen',
         'Eighteen', 'Nineteen', 'Twenty']
TENS = {30: 'Thirty', 40: 'Forty', 50: 'Fifty', 60: 'Sixty', 70: 'Seventy', 80: 'Eighty',
        90: 'Ninety'}


def numword(text):
    r"""A run of digits as a word. TeX control sequences take letters only, so a macro named after
    a value of n or of j has to spell the number out; \csFinR50 is not a valid name and fails
    with 'You already have nine parameters', a hundred lines from its cause."""
    v = int(text)
    if v <= 20:
        return UNITS[v]
    if v in TENS:
        return TENS[v]
    if v == 100:
        return 'Hundred'
    if v == 500:
        return 'FiveHundred'
    if v == 1000:
        return 'Thousand'
    return ''.join(UNITS[int(c)] for c in text)


def spell(name):
    r"""The macro name with every run of digits spelled out.

    The `of` of a name like csPi2of3 is capitalized first, and only there: a blanket replacement
    would turn csCoinPayoff into csCoinPayOff and quietly break a name the note already cites.
    """
    out = re.sub(r'(\d)of(\d)', r'\1Of\2', name)
    return re.sub(r'\d+', lambda m: numword(m.group(0)), out)


def main():
    merged = {}
    for path in sorted(glob.glob(os.path.join(macros.PARTDIR, '*.json'))):
        with open(path) as f:
            part = json.load(f)
        for k, v in part.items():
            if k in merged and merged[k] != v:
                raise SystemExit('%s is defined twice, as %r and as %r' % (k, merged[k], v))
            merged[k] = v
    # one derived number that needs two parts at once
    if 'csMixedTotal' in merged and 'csCoinPayoff' in merged:
        merged['csMixedRatioPct'] = '%.1f' % (
            100 * float(merged['csMixedTotal']) / (2 * float(merged['csCoinPayoff'])))
    os.makedirs(macros.MACDIR, exist_ok=True)
    with open(os.path.join(macros.MACDIR, 'numbers.tex'), 'w') as f:
        f.write('%% The numbers of the note, written by code/scripts/collect_macros.py.\n'
                '%% Do not edit: re-run the scripts instead.\n')
        for k in sorted(merged):
            f.write('\\newcommand{\\%s}{%s}\n' % (spell(k), merged[k]))
    print('wrote %d macros to out/macros/numbers.tex' % len(merged))
    renamed = [(k, spell(k)) for k in sorted(merged) if spell(k) != k]
    if renamed:
        print('%d names held digits and were spelled out, for example %s -> %s'
              % (len(renamed), renamed[0][0], renamed[0][1]))
    missing = [k for k in REQUIRED if k not in merged]
    if missing:
        print('MISSING, and the note cites them: %s' % ' '.join(missing))
    else:
        print('every macro the note cites is defined')
    for k in sorted(merged):
        print('  \\%s = %s' % (spell(k), merged[k]))


if __name__ == '__main__':
    main()
