# Competing for Secretaries: Threshold Rules with and without Coordination

Replication package for the paper "Competing for Secretaries: Threshold Rules with and without Coordination" and for its longer working paper.

## What is here

| | |
|---|---|
| `code/` | the scripts, the library they import, and every output the scripts write |
| `working_paper/competitive_rules_wp.pdf` | the working paper, which contains every result of the paper and additional material |
| `README.md`, `MANIFEST.md` | this file, and the size and checksum of every file |

Inside `code/`:

| | |
|---|---|
| `scripts/` | the Python scripts |
| `secretaries/` | the library: finite and continuous payoffs, best replies, the recursion for several employers, the equilibrium in randomized thresholds, dynamic programmes over rules that use the history |
| `out/` | everything the scripts write: macro files with the numbers quoted in the papers, table bodies, figures |
| `figstyle.py` | the style of the figures |
| `requirements.txt` | the Python environment in which the shipped outputs were produced |
| `LICENSE`, `LICENSES.md` | the licences |

## The paper and the code

Two employers interview the same applicants in the same order, and each wants the best applicant. An applicant who receives two offers yields no surplus to either employer. Each employer uses a threshold rule, which rejects a fixed number of applicants and makes an offer to the first applicant better than all earlier applicants. The paper gives the equilibria of this game in closed form, the outcome when one employer commits to her threshold, the symmetric equilibrium in randomized thresholds, the value of a public coin, and the equilibrium with any number of employers.

The results of the paper are proved. The code does three kinds of work.

- **It checks the closed forms.** Each formula is compared with at least one computation that does not use it: exact rational arithmetic, enumeration of all orders of the applicants for small numbers of applicants, numerical optimization, or simulation.
- **It computes the numbers that have no closed form.** The symmetric equilibrium in randomized thresholds, the jointly optimal thresholds, the values for many employers, and the best reply over rules that use the history of relative ranks.
- **It writes the numbers, tables and figures of the papers.** No number in the papers is typed by hand: each is a LaTeX macro written by a script.

## Data

The paper uses no data. Nothing is downloaded, and there is no `code/data/` folder.

## Requirements

Python 3.13 with the libraries of `code/requirements.txt` (numpy, scipy, matplotlib). No script needs LaTeX. The simulations use fixed seeds.

## How to run

From `code/`, in this order. The time of each script is the time of the run recorded at the end of this file.

```sh
cd code
python3 scripts/verify_finite_n.py         #  13 s
python3 scripts/verify_continuous.py       #   9 s
python3 scripts/mixed_equilibrium.py       # 182 s
python3 scripts/mixed_simulation.py        #  29 s
python3 scripts/many_employers.py          #  25 s
python3 scripts/small_n.py                 #   1 s
python3 scripts/extras.py                  # 201 s
python3 scripts/commitment.py              #  55 s
python3 scripts/duration.py                #   5 s
python3 scripts/tables.py                  #   1 s   reads out/finite_n.npz
python3 scripts/exact_fractions.py         #   1 s
python3 scripts/figures.py                 #   5 s   reads out/mixed_solution.npz and out/finite_n.npz
python3 scripts/collect_macros.py          #   1 s   writes out/macros/numbers.tex
python3 scripts/independent_checks.py      #  49 s   writes out/macros/numbers_checks.tex
python3 scripts/rank_history_reply.py      #   4 s
python3 scripts/many_deviation.py          #   3 s
python3 scripts/many_asymptotics.py        #   1 s
python3 scripts/general_gain.py            #   1 s
python3 scripts/planner_profile.py         #   6 s
python3 scripts/collect_history_many.py       #   1 s   writes out/macros/history_many_numbers.tex
python3 scripts/beyond_numbers.py          #   1 s   writes out/macros/beyond_numbers.tex
python3 scripts/general_equilibria_n4.py   #   1 s   prints a report, writes no file
```

The order matters in three places. `tables.py` and `figures.py` read files that `extras.py` and `mixed_equilibrium.py` leave in `out/`. `collect_macros.py` runs after the scripts listed before it, because it merges what each of them wrote to `out/macros/parts/` and stops if two scripts disagree about a macro. `beyond_numbers.py` runs last among the scripts that write macros, because it reads `out/macros/numbers.tex`.

## What each script does

"Paper" is the article; "WP" is the working paper. Sections are named by their subject, because the script headers number the sections differently from the papers.

| script | what it computes | what it writes | where it is used |
|---|---|---|---|
| `verify_finite_n.py` | the exact probabilities of the finite game, three ways: closed form, double sum, count over all orders; a simulation | `out/macros/parts/finite_n.json` | a check of the finite probabilities of both papers; its numbers are quoted in WP: numerical checks |
| `verify_continuous.py` | the continuous payoffs, the two pure equilibria, the jointly optimal pair, the equilibrium of the finite game at large numbers of applicants | `parts/continuous.json` | Paper and WP: equilibria, commitment and coordination |
| `mixed_equilibrium.py` | the symmetric equilibrium in randomized thresholds | `parts/mixed.json`, `out/mixed_solution.npz` | Paper and WP: coordination |
| `mixed_simulation.py` | the same equilibrium, simulated | `parts/mixed_sim.json` | a check; its numbers are not quoted |
| `many_employers.py` | the recursion, the thresholds and the payoffs with several employers | `parts/many.json` | Paper and WP: many employers |
| `small_n.py` | the game with two to four applicants over all stopping rules | `parts/small_n.json` | WP: small numbers of applicants |
| `extras.py` | collision probabilities, the jointly optimal profile, the finite game for a range of numbers of applicants, the variant with a tie-breaking coin | `parts/extras.json`, `out/finite_n.npz` | Paper: thresholds, many employers, the economics of the model; WP: the same and small numbers of applicants |
| `commitment.py` | the game in which one employer commits to her threshold | `parts/commitment.json` | Paper and WP: commitment |
| `duration.py` | the length of the search | `parts/duration.json`, `out/tables/tbl_duration.tex` | WP: the length of the search |
| `tables.py` | the table of the finite game | `out/tables/smalln.tex`, `smalln_note.tex` | WP: small numbers of applicants |
| `exact_fractions.py` | the equilibrium probabilities as fractions, up to 40 applicants | `out/tables/exact_fractions.tex` | WP: appendix |
| `figures.py` | the figures | `out/figures/*.pdf` | Paper: four figures; WP: five figures |
| `collect_macros.py` | merges `parts/*.json` | `out/macros/numbers.tex` | Paper and WP |
| `independent_checks.py` | independent checks that import nothing from `secretaries/` | `out/macros/numbers_checks.tex` | Paper: the economics of the model; WP: the same |
| `rank_history_reply.py` | the best reply to the equilibrium in randomized thresholds over rules that use the history of relative ranks | `out/macros/parts_history_many/rank_history.json` | Paper: conclusion; WP: coordination and numerical checks |
| `many_deviation.py` | with several employers, the payoff of a threshold moved past the threshold of a rival, for 2 to 500 employers | `parts_history_many/many_deviation.json` | WP: numerical checks |
| `many_asymptotics.py` | the total payoff times the number of employers, at large numbers of employers | `parts_history_many/many_asymptotics.json` | Paper and WP: many employers |
| `general_gain.py` | the gain from rules that use the history, at the threshold equilibria of small games | `parts_history_many/general_gain.json` | WP: small numbers of applicants |
| `planner_profile.py` | the jointly optimal thresholds with one to eight employers | `parts_history_many/planner_profile.json` | Paper and WP: many employers |
| `collect_history_many.py` | merges `parts_history_many/*.json` | `out/macros/history_many_numbers.tex` | Paper and WP |
| `beyond_numbers.py` | differences and ratios of numbers already computed | `out/macros/beyond_numbers.tex` | Paper: coordination, conclusion; WP: the same |
| `general_equilibria_n4.py` | the pure equilibria of the game with four applicants over all rules | a printed report | WP: the exact solution for small numbers of applicants |

`fig_best_response.pdf` is a copy of `fig_best_reply.pdf` under a second name.

## How a number travels from a script to the text

A script writes its numbers to a JSON file in `out/macros/parts/` or `out/macros/parts_history_many/`. `collect_macros.py` and `collect_history_many.py` turn these files into LaTeX macro files, one `\newcommand` per number. The papers read the four macro files of `out/macros/`, the table bodies of `out/tables/` and the figures of `out/figures/`. A number in the text of a paper is therefore the value a script computed, formatted by the script.

## The clean run

On 28 November 2026 the scripts were run in the order given, from a copy of `code/` with no `out/` folder, with Python 3.13.18, numpy 2.5.3, scipy 1.18.1 and matplotlib 3.11.2. Every script ended without error. The total time was about ten minutes.

- The four macro files and the four table bodies are identical, byte for byte, to the files the papers read.
- The figures are identical as images to the figures of the papers; the PDF files differ in their date.
- Every script was rerun.

Comments in `code/figstyle.py` were edited after that run; no line of code changed.

## Licences

The code is released under the MIT Licence (`code/LICENSE`). The outputs under `code/out/` are released under CC BY 4.0. `code/LICENSES.md` gives the details.
