"""Collecting the numbers the note quotes into LaTeX macros.

Each script writes its own numbers to out/macros/parts/<name>.json; collect_macros.py reads all of
them and writes out/macros/numbers.tex. Going through JSON rather than appending to the .tex file
means a script can be re-run on its own without duplicating a \\newcommand, which is an error
lualatex reports a hundred lines away from its cause.
"""
import json
import os

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(HERE, 'out')
FIGDIR = os.path.join(OUT, 'figures')
MACDIR = os.path.join(OUT, 'macros')
PARTDIR = os.path.join(MACDIR, 'parts')


def write_part(name, numbers):
    """Write one script's numbers. `numbers` maps a macro name (without the leading backslash)
    to the string the note will typeset."""
    os.makedirs(PARTDIR, exist_ok=True)
    for k in numbers:
        if not k.startswith('cs'):
            raise ValueError('every macro name in this paper begins with cs: %r' % k)
    with open(os.path.join(PARTDIR, name + '.json'), 'w') as f:
        json.dump(numbers, f, indent=1, sort_keys=True)
    print('wrote %d numbers to parts/%s.json' % (len(numbers), name))


def fmt(v, places=4):
    """A number as the note prints it: fixed places, and no minus sign on a rounded zero."""
    s = ('%.*f' % (places, v))
    if float(s) == 0.0:
        s = ('%.*f' % (places, 0.0))
    return s


HISTMANYDIR = os.path.join(MACDIR, 'parts_history_many')


def write_history_many(name, numbers):
    """Write the numbers of a script whose macros go to out/macros/history_many_numbers.tex.

    These are kept apart from the parts that collect_macros.py merges into numbers.tex, so that
    the scripts concerned can be run, and their macro file rebuilt by collect_history_many.py,
    without re-running the scripts behind numbers.tex."""
    os.makedirs(HISTMANYDIR, exist_ok=True)
    for k in numbers:
        if not k.startswith('cs'):
            raise ValueError('every macro name in this paper begins with cs: %r' % k)
        if any(c.isdigit() for c in k):
            raise ValueError('a macro name cannot hold a digit: %r' % k)
    with open(os.path.join(HISTMANYDIR, name + '.json'), 'w') as f:
        json.dump(numbers, f, indent=1, sort_keys=True)
    print('wrote %d numbers to parts_history_many/%s.json' % (len(numbers), name))
