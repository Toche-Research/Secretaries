"""Assemble out/macros/history_many_numbers.tex from out/macros/parts_history_many/*.json.

The scripts rank_history_reply.py, many_deviation.py, many_asymptotics.py, general_gain.py and
planner_profile.py write their numbers there. A name defined twice with different values is an error, and so is a
name that numbers.tex already defines, since LaTeX would stop on the second \\newcommand.

Run:  python3 scripts/collect_history_many.py
"""
import glob
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from secretaries import macros                                          # noqa: E402


def defined_in(path):
    if not os.path.exists(path):
        return set()
    with open(path) as f:
        return set(re.findall(r'\\newcommand\{\\(\w+)\}', f.read()))


def main():
    merged = {}
    for path in sorted(glob.glob(os.path.join(macros.HISTMANYDIR, '*.json'))):
        with open(path) as f:
            part = json.load(f)
        for k, v in part.items():
            if k in merged and merged[k] != v:
                raise SystemExit('%s is defined twice, as %r and as %r' % (k, merged[k], v))
            merged[k] = v
    taken = set()
    for other in ('numbers.tex', 'numbers_checks.tex', 'beyond_numbers.tex'):
        taken |= defined_in(os.path.join(macros.MACDIR, other))
    clash = sorted(set(merged) & taken)
    if clash:
        raise SystemExit('already defined in another macro file: %s' % ' '.join(clash))
    with open(os.path.join(macros.MACDIR, 'history_many_numbers.tex'), 'w') as f:
        f.write('%% Written by code/scripts/collect_history_many.py. Do not edit: re-run the scripts.\n')
        for k in sorted(merged):
            f.write('\\newcommand{\\%s}{%s}\n' % (k, merged[k]))
    print('wrote %d macros to out/macros/history_many_numbers.tex' % len(merged))
    for k in sorted(merged):
        print('  \\%s = %s' % (k, merged[k]))


if __name__ == '__main__':
    main()
