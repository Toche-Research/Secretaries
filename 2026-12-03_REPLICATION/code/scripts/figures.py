"""The five figures of the note, drawn through figstyle.py.

Run after mixed_equilibrium.py and extras.py, which leave the data they need in out/.

  fig_humps.pdf       own payoff against own threshold, given the opponent's
  fig_best_reply.pdf  the two best-response curves and the equilibria (also as fig_best_response)
  fig_mixed.pdf       the symmetric mixed equilibrium
  fig_many.pdf        m employers
  fig_finite_n.pdf    the finite-n equilibrium converging to the continuous limit

Run:  python3 scripts/figures.py
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import figstyle as fs                                                  # noqa: E402
import matplotlib.pyplot as plt                                        # noqa: E402,E402
from secretaries import core, macros, mixed                            # noqa: E402

fs.setup()
OUT = macros.FIGDIR


def fig_humps():
    """Own payoff against own threshold, the opponent at y*. Two humps, a zero between them."""
    xs, ys, p1, p2 = core.nash_pair()
    fig, ax = plt.subplots(figsize=(5.0, 3.1))
    zl = np.linspace(1e-4, ys - 1e-9, 800)
    zr = np.linspace(ys + 1e-9, 1 - 1e-9, 800)
    ax.plot(zl, [core.pi_leader(z, ys) for z in zl], color=fs.BLUE)
    ax.plot(zr, [core.pi_follower(z, ys) for z in zr], color=fs.ORANGE)
    ax.axvline(ys, color=fs.INK2, lw=0.8, ls='--')
    ax.plot([ys], [0.0], 'o', color=fs.INK, ms=3.5)
    zf = core.follower_br(ys)
    ax.plot([xs], [p1], 'o', color=fs.BLUE, ms=4)
    ax.plot([zf], [core.pi_follower(zf, ys)], 'o', color=fs.ORANGE, ms=4)
    zr = 0.34                                    # right side of the left hump, height about 0.14
    ax.annotate("leader's win probability,\n$z\\ln(y^\\ast/z)$", xy=(zr, core.pi_leader(zr, ys)),
                xytext=(ys / 2, 0.258), ha='center', va='top', fontsize=fs.ANNOT, arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.annotate("follower's win probability,\n$-(z-y^\\ast)\\ln z$", xy=(zf, core.pi_follower(zf, ys)),
                xytext=((ys + 1) / 2, 0.15), ha='center', fontsize=fs.ANNOT, arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.annotate('leading is worth about %.4f,\nfollowing about %.4f'
                % (p1, core.pi_follower(zf, ys)), xy=(xs, p1), xytext=(0.26, 0.078),
                fontsize=fs.ANNOT, ha='center', va='top', arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.annotate(r'$z=y^\ast$: certain collision', xy=(ys, 0.0), xytext=(0.60, -0.030),
                fontsize=fs.ANNOT, arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.set_xlabel(r'own threshold $z$')
    ax.set_ylabel(r'own chance of hiring the best')
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.06, 0.27)
    ax.set_yticks([-0.05, 0, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax.set_xticks([0, xs, ys, 1])
    ax.set_xticklabels(['0', r'$x^\ast$', r'$y^\ast$', '1'])
    ax.grid(True, axis='y')
    ax.axhline(0.0, color=fs.INK2, lw=0.6)
    fs.save(fig, 'fig_humps', OUT)


def fig_best_reply():
    """The two best-response curves, the two equilibria, the jointly optimal pair."""
    xs, ys, p1, p2 = core.nash_pair()
    xc, yc, pc1, pc2, Wc, _ = core.joint_optimum()
    fig, ax = plt.subplots(figsize=(4.3, 4.0))
    yy = np.linspace(1e-4, 1 - 1e-9, 600)
    ax.plot(yy / math.e, yy, color=fs.BLUE)                 # leader: x = y/e
    xx = np.linspace(1e-4, 0.999, 600)
    ax.plot(xx, [core.follower_br(v) for v in xx], color=fs.ORANGE)
    ax.plot([0, 1], [0, 1], color=fs.INK2, lw=0.7, ls='--')
    ax.plot([xs], [ys], 'o', color=fs.INK, ms=4.5)
    ax.plot([ys], [xs], 'o', color=fs.INK, ms=4.5, mfc='white')
    ax.plot([xc], [yc], 's', color=fs.AQUA, ms=4.5)
    ax.annotate(r'$x=R(y)=y/e$', xy=(0.80 / math.e, 0.80), xytext=(0.30, 0.95), ha='right',
                fontsize=fs.ANNOT, arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.annotate(r'$y=S(x)$: $\ln y=x/y-1$', xy=(0.62, core.follower_br(0.62)),
                xytext=(0.40, 0.95), fontsize=fs.ANNOT, arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.annotate(r'$(x^\ast,y^\ast)$', xy=(xs, ys), xytext=(0.30, 0.50),
                fontsize=fs.ANNOT, arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.annotate('the same pair with\nthe roles exchanged', xy=(ys, xs), xytext=(0.52, 0.10),
                fontsize=fs.ANNOT, arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.annotate('jointly optimal', xy=(xc, yc), xytext=(0.03, 0.77),
                fontsize=fs.ANNOT, arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.annotate(r'$45^\circ$: certain collision', xy=(0.80, 0.80), xytext=(0.70, 0.50),
                fontsize=fs.ANNOT, arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.set_xlabel(r'lower threshold $x$')
    ax.set_ylabel(r'upper threshold $y$')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True)
    fs.save(fig, 'fig_best_reply', OUT)
    # the coordinator's earlier list of names asked for fig_best_response; the same figure is
    # written under both names so that either reference resolves.
    import shutil
    shutil.copyfile(os.path.join(OUT, 'fig_best_reply.pdf'),
                    os.path.join(OUT, 'fig_best_response.pdf'))


def fig_mixed():
    """The symmetric mixed equilibrium: the distribution, its density, and the flat payoff."""
    d = np.load(os.path.join(macros.OUT, 'mixed_solution.npz'))
    a, b = float(d['a']), float(d['b'])
    fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.6))
    ax = axes[0]
    z = np.concatenate(([1e-4, a], d['z'], [b, 1.0]))
    F = np.concatenate(([0.0, 0.0], d['F'], [1.0, 1.0]))
    ax.plot(z, F, color=fs.BLUE)
    for v, lab in ((a, r'$a$'), (b, r'$b$')):
        ax.axvline(v, color=fs.INK2, lw=0.8, ls='--')
    ax.set_xlabel(r'threshold $z$')
    ax.set_ylabel(r'$F(z)$')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xticks([0, a, b, 1])
    ax.set_xticklabels(['0', r'$a$', r'$b$', '1'])
    ax.grid(True)
    ax = axes[1]
    ax.plot(d['z'], d['f'], color=fs.ORANGE)
    ax.plot([a, a], [0, float(d['f'][0])], color=fs.ORANGE, lw=0.8, ls='--')
    ax.plot([b, b], [0, float(d['f'][-1])], color=fs.ORANGE, lw=0.8, ls='--')
    ax.set_xlabel(r'threshold $z$')
    ax.set_ylabel(r'density $f(z)$')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 3.3)
    ax.set_xticks([0, a, b, 1])
    ax.set_xticklabels(['0', r'$a$', r'$b$', '1'])
    ax.grid(True)
    short = dict(fs.LEADER, shrinkA=14)          # leaders start below the label: room under it
    ax.annotate('finite at both ends', xy=(a, float(d['f'][0])), xytext=(0.30, 3.0),
                fontsize=fs.ANNOT, arrowprops=short, bbox=fs.LABELBOX)
    ax.annotate('', xy=(b, float(d['f'][-1])), xytext=(0.52, 3.0), arrowprops=short)
    ax = axes[2]
    zz = np.linspace(1e-4, 0.999, 500)
    pi = np.array([mixed.pi_against(v, {'a': a, 'b': b, 'sol': None}) if (v <= a or v >= b)
                   else np.nan for v in zz])
    ax.plot(zz, pi, color=fs.INK, lw=1.0)
    ax.plot(d['pi_z'], d['pi'], color=fs.BLUE, lw=2.0)
    ax.axhline(a, color=fs.BENCH, lw=0.8, ls='--')
    ax.set_xlabel(r'own threshold $z$')
    ax.set_ylabel(r'$\Pi(z\mid F)$')
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.15)
    ax.set_xticks([0, a, b, 1])
    ax.set_xticklabels(['0', r'$a$', r'$b$', '1'])
    ax.grid(True)
    ax.annotate('flat at about %.4f on $[a,b]$' % a, xy=(0.40, a), xytext=(0.13, 0.135),
                fontsize=fs.ANNOT, arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    for ax, lab in zip(axes, ('(a)', '(b)', '(c)')):
        ax.set_title(lab, loc='left')
    fig.subplots_adjust(wspace=0.42)
    fs.save(fig, 'fig_mixed', OUT)


def fig_many():
    """m employers: the thresholds against j/m, and the total against m with the 4/m law."""
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axes[0]
    cmap = plt.get_cmap(fs.SEQ)
    for i, m in enumerate((1, 2, 5, 20)):
        x, pi, W, rho = core.many_employers(m)
        jj = np.arange(1, m + 1) / m
        ax.plot(jj, [x[j] for j in range(1, m + 1)], marker='o' if m <= 5 else None, ms=3,
                ls='none' if m == 1 else '-',          # m=1 is a single point: no line in the legend
                color=cmap(0.12 + 0.72 * i / 3), label=r'$m=%d$' % m)
    uu = np.linspace(0, 1, 200)
    ax.plot(uu, uu ** 2, color=fs.INK, ls='-', lw=1.0)
    ax.annotate(r'$(j/m)^2$', xy=(0.80, 0.64), xytext=(0.62, 0.86), fontsize=fs.ANNOT,
                arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.set_xlabel(r'$j/m$')
    ax.set_ylabel(r'equilibrium threshold $x_j$')
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.0)
    ax.grid(True)
    ax.legend(loc='upper left')
    ax.set_title('(a)', loc='left')
    ax = axes[1]
    ms = np.arange(1, 41)
    Ws = np.array([core.many_employers(m)[2] for m in ms])
    pis = np.array([core.many_employers(m)[1][m] for m in ms])
    ax.plot(ms, Ws, marker='o', ms=3, color=fs.BLUE, label=r'total $W_m$')
    ax.plot(ms, pis, marker='s', ms=3, color=fs.ORANGE, label=r'latest, $\Pi_m$')
    ax.plot(ms, 4.0 / ms, color=fs.INK2, ls='--', lw=1.0)
    ax.plot(ms, 4.0 / ms ** 2, color=fs.INK2, ls='-.', lw=0.8)
    ax.axhline(1 / math.e, color=fs.INK, lw=0.8, ls='-')
    ax.annotate(r'$4/m$', xy=(3, 4 / 3), xytext=(5.0, 1.9), fontsize=fs.ANNOT,
                arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.annotate(r'$4/m^2$', xy=(8, 4 / 64), xytext=(20.0, 0.032), fontsize=fs.ANNOT,
                arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.annotate(r'$1/e$', xy=(33, 1 / math.e), xytext=(20, 0.60),
                fontsize=fs.ANNOT, arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.set_xlabel(r'number of employers $m$')
    ax.set_ylabel('chance of hiring the best')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(1, 42)
    ax.grid(True)
    ax.legend(loc='lower left')
    ax.set_title('(b)', loc='left')
    fig.subplots_adjust(wspace=0.33)
    fs.save(fig, 'fig_many', OUT)


def fig_finite_n():
    """The finite-n equilibrium thresholds and total against the continuous limit."""
    d = np.load(os.path.join(macros.OUT, 'finite_n.npz'))
    n, r, s, p1, p2 = d['n'], d['r'], d['s'], d['p1'], d['p2']
    xs, ys, l1, l2 = core.nash_pair()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9))
    ax = axes[0]
    ax.plot(n, r / n, color=fs.BLUE, lw=1.1, label=r'$r/n$')
    ax.plot(n, s / n, color=fs.ORANGE, lw=1.1, label=r'$s/n$')
    ax.axhline(xs, color=fs.BENCH, lw=0.8, ls='--')
    ax.axhline(ys, color=fs.BENCH, lw=0.8, ls='--')
    ax.annotate(r'$x^\ast\approx%.4f$' % xs, xy=(150, xs), xytext=(70, 0.30), fontsize=fs.ANNOT,
                arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.annotate(r'$y^\ast\approx%.4f$' % ys, xy=(150, ys), xytext=(70, 0.66), fontsize=fs.ANNOT,
                arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.set_xlabel(r'number of applicants $n$')
    ax.set_ylabel('equilibrium thresholds, as fractions')
    ax.set_xlim(2, 200)
    ax.set_ylim(0, 0.8)
    ax.grid(True)
    ax.legend(loc='lower right')
    ax.set_title('(a)', loc='left')
    ax = axes[1]
    ax.plot(n, p1 + p2, color=fs.INK, lw=1.1, label='total')
    ax.plot(n, p1, color=fs.BLUE, lw=1.1, label='leader')
    ax.plot(n, p2, color=fs.ORANGE, lw=1.1, label='follower')
    for v in (l1 + l2, l1, l2):
        ax.axhline(v, color=fs.BENCH, lw=0.8, ls='--')
    ax.annotate('limits about %.4f, %.4f and %.4f' % (l1, l2, l1 + l2), xy=(120, l1 + l2),
                xytext=(35, 0.300), fontsize=fs.ANNOT, arrowprops=fs.LEADER, bbox=fs.LABELBOX)
    ax.set_xlabel(r'number of applicants $n$')
    ax.set_ylabel('chance of hiring the best')
    ax.set_xlim(2, 200)
    ax.set_ylim(0.1, 0.65)
    ax.grid(True)
    ax.legend(loc='upper right', ncol=3, columnspacing=1.0, handlelength=1.2)
    ax.set_title('(b)', loc='left')
    fig.subplots_adjust(wspace=0.33)
    fs.save(fig, 'fig_finite_n', OUT)


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    fig_humps()
    fig_best_reply()
    fig_mixed()
    fig_many()
    fig_finite_n()
    print('figures written to %s' % OUT)
