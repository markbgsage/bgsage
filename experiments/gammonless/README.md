# Gammonless Stage 13 and Stage 14

Local Windows CPU experiment, 2026-12-16. Based on engine `fd66014` and
production `sl_s13_cubeful.dcfn` (SHA-256 prefix `37fe7c59`). The ordinary
model file is unchanged. Rebuild the native module before using these APIs.

## Using the variant

Pass `gammonless=True` to the Stage 13 or Stage 14 analysis methods, with `beaver=True`
or `False`. At every cube level a completed game pays the cube once. A drop
pays the stake before the offer. After a beaver the receiver retains the cube
at four times its previous value. The normal cube cap still applies. The engine
ignores Jacoby. The rule also reaches the checker filter, the recursive search,
the rollouts and their variance reduction, and the native path recorder.

The physical five-way probabilities remain available. Their generic
`probs.equity` uses regular backgammon multipliers. Read `cubeless_equity`
on the analysis result for the win-only value, 2 × P(win) − 1. The 78-way
settlement head masks all gammon and backgammon payouts at all levels.
Its distribution is an estimate from the existing network. It was not
retrained to predict gammonless settlements. The engine ranks decisions
using a separate scalar value.

## Experimental Stage 14

Stage 14 uses the same frozen evaluator and fitted coefficients. The
1P choice screen receives the gammonless cube context. Internal search
and rollout screening use a separate packed copy of the fast screen
with a centered, zero-premium context. This keeps candidates consistent
when no-double, take and beaver branches share a move list. The subsequent
evaluation uses each branch's actual owner, cap and beaver rules. The
ordinary close-play adjustment is disabled because it predicts equity
including gammon premiums. At 2P and 1T, the engine combines estimates
for each response before selecting the cheaper response. This also keeps
roll details and rollout error estimates tied to the chosen branch.

On 2026-12-18, the Stage 14 control matched ordinary Stage 14 with Jacoby
off for all 441 bearoff pairs at 1P and 2P. ND and double/take RMSE against
exact recursion were .01483/.02328 at 1P and .00757/.01356 at 2P in
original cube units. Reproduce with
`python experiments/gammonless/bearoff.py --model stage14`.
In 100 Stage 14 1P versus 2P games (seed 1826, beavers enabled), every
absolute score equaled the final cube and every luck value was finite.
These checks cover scoring and consistency. The calibration and held-out
results below are for Stage 13 only.

## Stage 13 evaluation

All three approaches share move generation, exact settlement and cube rules.
They use ordinary S13 with Jacoby off after both players have borne off.
When the cap makes the cube dead, the remaining gammon-sensitive positions
use S13's double match point (DMP) value. A live cube requires separate
values for each owner's doubling rights.

* `gammonless="zero_price"` suppresses the current and future gammon and
  backgammon premiums and the Jacoby transition in the existing context.
* `gammonless="janowski"` evaluates the frozen board representation in
  DMP context. It interpolates 70% of the way from this dead-cube value
  to the gammonless live-cube value, using the existing finite-cap adjustment.
* `gammonless=True` uses the fitted policy. Four coefficients per ownership
  state adjust the Janowski estimate using its difference from DMP and three
  functions of DMP equity. The adjustment vanishes at certain wins and losses.
  At checker leaves the next player's available double is evaluated explicitly,
  including a separate capped beaver where applicable. See
  [gammonless_no_double](../../cpp/src/cube.cpp) and
  [gammonless_value](../../cpp/include/bgbot/direct_cubeful.h).

The fit uses ridge regression (penalty 0.1) on the no-double and take
branches. Every fifth training game was used to compare four features
with a fifth feature derived from the zero-price estimate. Adding it worsened
centered and opponent-owned validation RMSE and barely helped player-owned
RMSE. The four-feature fit then used the full training set. This is a small
calibration layer on frozen networks. No neural parameters were fine-tuned.

## Held-out results

Training sampled every sixth turn from 240 seeded checker games and assigned
a centered cube at 1 or a player-owned cube at 2. The sample contains 1,731
unique positions. Each received 36 full-game paired rollout trials. Another
72 games with a different seed supplied 524 held-out positions, 37 of them
races, with 144 trials per position. The test excludes training boards.
Both sets used 1P Janowski gammonless play with beavers off and an uncapped
cube for the reference rollouts.

| Policy | 1P ND RMSE | 1P take RMSE | 2P ND RMSE | 2P take RMSE |
| --- | ---: | ---: | ---: | ---: |
| Zero prices | .10690 | .14102 | .12447 | .10554 |
| DMP + Janowski | .06102 | .04759 | .05579 | .05173 |
| Fitted | .05643 | .04365 | .04821 | .03744 |

ND is per current cube. Take is per doubled cube, so divide the API's
`equity_dt` by two for this table. The fitted 2P mean loss on the offer
decision was .00082 per current cube versus .00216 for Janowski and .01704
for zero prices. This compares the selected offer against the higher of
the reference ND and the reference offer value, with the latter capped at +1.

One seeded checker roll per test board produced 89 disagreements among
the three 1P policies. Paired 144-trial full rollouts of their distinct
recommendations gave mean losses over all 524 rolls of .00114 (fit),
.00119 (Janowski) and .00246 (zero prices), relative to the best of the
nominated plays. Agreement contributes zero by construction. The small
difference between the first two is inconclusive.

These references have sampling error and depend on the Janowski policy.
They exercise useful comparisons, but cannot establish optimal play or
an absolute PR. The fit did not use capped or beaver-enabled labels.
Dedicated backgame sets and independent deeper reference policies would
help assess transfer to those positions.

## Controls and reproduction

For the centered cube at 1 with beavers off, all 441 two-checker versus
two-checker home board pairs matched ordinary S13 with Jacoby off at both
1P and 2P. Against exact 21-roll recursion, ND and double/take RMSE in
**original** cube units were .01483/.02328 at 1P and .00565/.00973 at 2P.
In 200 games of 1P versus 2P with beavers allowed, all absolute scores
equaled the final cube. This was a settlement check.

All 20 tests in [test_gammonless.py](../../tests/test_gammonless.py) passed.
Across 16 test files, 412 passed, 9 skipped for missing `contact.bm` and
46 failed. A local release rebuild of `fd66014` reproduced the same 46
failures with matching test names and failure messages. They were in
`test_2ply_details.py` (6), `test_checker_cube_symmetry.py` (5),
`test_cube_tree_probs.py` (6) and `test_vr_and_dead_cube.py` (29).

Run from the engine root with the local release extension in `build` and
the Python package in `python` on the module path. Data generation uses
exclusive creation under `logs/gammonless` to preserve previous results.
Run the scoring commands directly when those files are already available.

```sh
python experiments/gammonless/train.py train
python experiments/gammonless/train.py test --games 72 --trials 144 --seed 1712 --threads 8
python experiments/gammonless/fit.py
python experiments/gammonless/fit.py --test
python experiments/gammonless/checkers.py
python experiments/gammonless/bearoff.py
python -m bgsage.h2h --a 1P --b 2P --gammonless --beaver --games 200 --workers 4 --seed 1826
python -m pytest tests/test_gammonless.py
```

The fit script prints the coefficients. Runtime values are compiled into
`cpp/src/cube.cpp`. Rebuilding after changing the fit is required.
