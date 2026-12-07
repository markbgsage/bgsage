# Distilling the match cube-vig correction

S11 `branch_net` can estimate both match cube branches without generating checker moves. The estimator learned from the exhaustive one-roll rule transfer. On the 4,000 held-out turns at each match score it retained most of the improvement over static transfer. At 5-away/3-away the measured gap from exhaustive evaluation was within rollout uncertainty. The exhaustive method was more accurate at 2-away/4-away and 3-away/7-away. [Held-out results](artifacts_match_fast/heldout.json)

| Match, roller away first | Janowski | Static transfer | Distilled transfer | Exhaustive 21-roll | Distilled minus exhaustive, paired 95% interval |
|---|---:|---:|---:|---:|---:|
| 2-away/4-away | .08247 | .08044 | .03826 | .03371 | +.00455 [+.00308, +.00606] |
| 5-away/3-away | .03107 | .03019 | .02929 | .02926 | +.00004 [−.00054, +.00054] |
| 3-away/7-away | .04681 | .04226 | .03246 | .03037 | +.00209 [+.00088, +.00321] |

Entries are RMSE against the same paired rollout vig, normalized to the root's single-win/single-loss equity scale. The intervals resample whole games 10,000 times. All three paired intervals for distilled minus static transfer were below zero. Unlimited settings retain the existing reference network and static rule transfer. [Benchmark protocol](RULE_TRANSFER.md)

## Estimator

For each of no double and ordinary double/take, start with the published unlimited network's branch continuation in units of the branch's current stake. Hold the checker probabilities fixed and give the opponent the next cube opportunity. Compute their optimal Janowski decision under each rule set, convert its sign back to the original roller, and add the match-minus-unlimited difference to the network anchor. Clamp this estimate to the branch's match settlement and ownership bounds. The auxiliary unlimited calculation compares ordinary take and pass, while the unlimited network anchor was fitted under Jacoby with beavers.

Add a learned residual to this branch estimate. A single fully connected network uses 72 inputs, 96 and 48 tanh hidden units, and one linear output. The inputs include the bounded five checker probabilities, cube owner, both pip counts, race and checker locations, both away scores divided by the branch stake, MET payouts for two, three and four stake units in each direction, cubeless and static Janowski values, both fixed-probability next-roller decisions, and tactical features from the existing checker encoding. Every shared input is standardized with its training mean and scale and clipped to [−6, +6]. The same weights apply to all scores, both players and both branches. Pure races use the ordinary pip-count-based cube efficiency when computing the Janowski inputs. [Feature definitions](match_fast_features.py) · [Frozen parameters](artifacts_match_fast/selected_model.json)

Project the corrected branch again onto its payout and cube-ownership bounds. Score-dead cubes and Crawford play give cubeless equity. Terminal outcomes and positions on which every possible play finishes at the same award use exact settlement. Convert the accepted-double continuation from doubled-stake units through match-winning chance to root units, then compare the legal offers and responses. For a checker play, negate the opponent's canonical vig and add it to the mover's own checker-network cubeless equity. The ordinary branch model still applies when the cube is available only to the opponent.

## Training and score generalization

The same 10,000 training, 2,000 validation and 4,000 held-out draw occurrences underlie all three original match settings. The labels for distillation were **21-roll teacher forecasts**. Training added 43,200 score/position pairs from 24 further match scores and used 73,200 score/position pairs in total. Validation added 12,600 pairs drawn from seven unseen scores, for a total of 18,600. Fixed branches were excluded from the training loss and restored exactly during evaluation. Dense raw board features increased pilot validation error. The selected model uses a subset of tactical checker features. [Training code](match_fast_fit.py) · [Extra score sampling](match_fast_teachers.py)

Selection minimized an average across validation scores of 70% optimal vig RMSE and 30% own-stake branch RMSE against the teacher. The selected 96×48 model reached 0.01622 on this criterion at epoch 50; the 64×32 candidate reached 0.01677. The parameter file was locked before evaluating the rollout labels. [Validation by score](artifacts_match_fast/general_tactical_validation.json) · [Selection lock](artifacts_match_fast/selection.json)

Five additional scores were omitted from both training and model selection. At each score 512 independently sampled held-out turns were priced using the exhaustive teacher. These are **agreement with the 21-roll estimate**; separate rollout labels were available at the three match scores in the first table.

| Unseen match | Static vs teacher RMSE | Distilled vs teacher RMSE |
|---|---:|---:|
| 2-away/8-away | .07254 | .02064 |
| 4-away/7-away | .02676 | .01576 |
| 6-away/5-away | .00965 | .00885 |
| 9-away/3-away | .01589 | .01041 |
| 15-away/5-away | .01873 | .01156 |

The training scores reached 17-away. Score and input clipping, exact dead cubes and match bounds also apply at longer scores. The performance on an untested match score must be estimated separately. [Detailed held-out errors](artifacts_match_fast/heldout.json)

## Reproduction

Run from the engine repository with a matching S11 Python extension. `BGSAGE_BUILD_DIR` can point at its build directory. The three `*_extra.jsonl.gz` files in `artifacts_match_fast` contain the teacher ND and DT values in their respective stake units and the draw IDs needed to reproduce the fit. The original five-rule forecasts and board features are in the existing experiment archives. To reproduce the bootstrap report using the frozen student, generate the pooled rollout references and build the held-out inputs first.

```sh
python experiments/cube_vig/archive_rule_transfer.py replay --output logs/cube_vig_rule_transfer
python experiments/cube_vig/match_fast_features.py test
python experiments/cube_vig/match_fast_features.py test --extra
python experiments/cube_vig/match_fast_fit.py test
```

To refit, run both feature commands for each of `train` and `validation`, replacing `test` with the appropriate split. The following commands reproduce the fitting and selection procedure. The original fit used PyTorch 2.10 and CUDA. Re-exporting the published checkpoint requires only NumPy and produces the embedded C++ weights directly.

```sh
python experiments/cube_vig/match_fast_fit.py fit --epochs 95 --extra --board tactical
python experiments/cube_vig/match_fast_fit.py select
python experiments/cube_vig/match_fast_export.py experiments/cube_vig/artifacts_match_fast/selected_model.json cpp/include/bgbot/cube_vig_match_fast.h
```

## Search latency

Profiling the exhaustive calculation on 1,152 live validation positions found an average of 435 legal checker endpoints per position across the 21 rolls. Evaluating the candidates with S11 accounted for 79.5% of the time. Pricing the branches took 11.2%, evaluating the chosen moves from the next roller's perspective took 5.2%, and move generation took 3.5%. Reusing checker-network activations sped up the exact calculation by about 1.5×. A six-roll approximation took 109 µs for the correction alone and scored 0.03748, 0.03036 and 0.03232 against the rollouts in the three table settings. The distilled model avoids those child checker evaluations.

The distilled model reduced mean public 1P cube-action time to 14–17 µs and 2P time to 0.98–1.44 ms at the three benchmark match scores. At 2P it was 107–147 times faster than evaluating the original 21-roll correction at the search leaves. Janowski remained faster at both depths.

| Match, roller away first | Janowski 1P (µs) | 21-roll 1P (µs) | Distilled 1P (µs) | Janowski 2P (ms) | 21-roll 2P (ms) | Distilled 2P (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 2-away/4-away | 11.9 | 428.1 | 14.2 | 0.276 | 105.66 | 0.985 |
| 5-away/3-away | 12.2 | 646.5 | 15.2 | 0.279 | 190.03 | 1.437 |
| 3-away/7-away | 11.9 | 674.9 | 16.6 | 0.275 | 186.56 | 1.269 |

These are elapsed times per Python `BgBotAnalyzer.cube_action` call on Windows using a CPU Release build, one search thread pinned to one logical processor of an Intel Core i9-14900F. Both builds used the same shuffled held-out turn occurrences and all five rule settings, with 1,000 positions per setting at 1P and 96 at 2P. Each position ran twice with model order reversed. The benchmark warmed each engine and cleared its search cache before each N-ply measurement. The Janowski column uses the distilled model's build. Both builds' Janowski controls, medians, 95th percentiles and native binary hashes are in the timing report. [Timing report](artifacts_match_fast/latency.json) · [Benchmark driver](match_fast_latency.py)

A 3P spot check on six positions per score gave mean times of 21.9, 25.7 and 27.5 ms in table order, versus 2.06, 3.94 and 2.48 seconds with the 21-roll correction. The standalone mobile C API also completed all 20 two-ply checker and cube cases on this desktop. The two checker searches that had exceeded the one-second budget completed in 13.0 ms at 5-away/1-away and 28.8 ms at 3-away/5-away. A separate run of the full 1P and 2P suite passed all 40 cases with maximum absolute error below 0.00000049 relative to Python. [Mobile parity suite](../../mobile/test_parity.py)
