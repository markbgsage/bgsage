# Calibrating Janowski cube life for S11R3

The unlimited calibration reduced cube-vig RMSE from **0.02827 to 0.02595** on 4,000 sampled turns scored with Jacoby and beavers both on and both off. On 1,600 independently drawn pure races with fresh paired rollouts, RMSE fell from **0.01623 to 0.01303**, a **19.7% reduction**. This calibration changes the cube-life index in regular Janowski. The deployed match calculation uses its previous index. The ridge and branch-net models retain the starting points they were trained with.

## Production parameters

Let `p` be half the sum of the two sides' pip counts. Use the engine's physical race predicate. The checker network selected to evaluate the position does not enter this choice.

| Position | Previous index | Calibrated unlimited index | Match index |
| --- | --- | --- | --- |
| Contact | 0.68 | 0.75870610 | 0.68 |
| Pure race | clamp(0.55 + 0.00125 × p, 0.60, 0.70) | Piecewise linear curve below | clamp(0.55 + 0.00125 × p, 0.60, 0.70) |

| Average pips | 0 | 15 | 35 | 60 | 90 and above |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unlimited race cube life | 0 | 0.42325204 | 0.58122122 | 0.68634107 | 0.74038635 |

Interpolate between adjacent knots and hold the last value above 90 pips. Use the same index on the no-double and take continuations. For either branch, Janowski prices its continuation as `dead + x × (live − dead)`. The payout rules, stake, cube ownership, legal offers and the opponent's reply still determine the final cubeful equity. The index stays in [0, 1], so each interpolated branch remains between its endpoints. The same unlimited curve applies to mixed Jacoby/beaver combinations and finite cube caps. The rollout benchmarks covered uncapped play with both options on or both off. [Full-precision fit](artifacts_janowski_life/joint_fit.json)

## Target and sample

The forecast is **optimal pre-roll cubeful equity minus the roller's cubeless equity**. Each label subtracts an independent fixed-stake cubeless full-game rollout from the optimal cubeful branch of a two-ply S11R2 rollout. Each forecast uses the bounded S11R3 checker probabilities with the original cube stake and owner. Unlimited equity is in points per starting cube. Match equity is converted from match-winning probability with the match equity table at the starting score and stake. This same conversion supplies the cubeless anchor. Smaller RMSE is better.

The source population consists of pre-roll visits in played unlimited games. Sampling gives each eligible visit the same inclusion probability within its split. Repeated positions retain their frequency. The splits use disjoint games. Common openings can therefore occur in multiple splits. The same held-out turns are evaluated under every rule setting, so the match results describe those scores on an unlimited-game position distribution.

| Split | Source games | Eligible visits | Sampled turns, both rules on | Sampled turns per other setting |
| --- | ---: | ---: | ---: | ---: |
| Train | 4,000 | 173,280 | 10,000 | 2,000 |
| Validation | 800 | 34,493 | 2,000 | 800 |
| Test | 1,600 | 68,079 | 4,000 | 4,000 |

The four alternative-rule train/validation panels use a reproducible hash draw of the original visits. Parallelizor generated four 144-trial replicates per distinct state and setting. Each setting receives equal weight in a pooled fit or score, while turns retain their empirical frequency within a setting. Uncertainty intervals resample whole source games with the same draws for every model and rule. [New labels and execution manifest](artifacts_janowski_life/rule_labels_manifest.json) · [Sampling audit](artifacts_janowski_life/independent_audit.json)

## Model selection and the five-rule experiment

All fitted candidates used one contact constant and a bounded, non-decreasing race function of average pips. Training minimized squared error on optimal vig, including the choice between rolling, doubling, taking, passing and legal beavers. Candidates included a constant race index, a straight line and three-, five- or seven-knot curves. Validation selected the fewest knots within 0.0001 of the lowest race RMSE. Computing the objective from the native no-double and ordinary take endpoints matched direct native evaluations within 0.00000086.

1. The first fit used only unlimited with Jacoby and beavers on. It supplied a frozen reference candidate.
2. The five-rule study fit one shared calibration and separate unlimited/match calibrations using the training data. All parameters were frozen before opening the 4,000-turn test. Equal-rule validation RMSE was 0.05063 for historical Janowski, 0.04089 for the reference-only fit, 0.04018 for the shared fit and 0.03986 for separate fits. A rule-class split required an improvement of at least 0.0005 over the best shared model and improvement at two of the three match scores. It gained 0.00033 and improved one match score. The shared candidate therefore entered the original five-rule test.
3. The production question then narrowed to unlimited play. The unlimited-specific candidate was already frozen. It had been chosen and fit on the two unlimited train/validation panels. We scored those same parameters on the original test and subsequently evaluated them on independent panels. The original test had already been opened for the five-rule comparison. Fresh confirmation is reported separately below.

The shared experimental candidate had contact index 0.806081 and race index `0.864845 × min(p/40, 1)`. Its held-out gains varied by score. The 5-away/3-away regression and weak unlimited-race result argue against using that curve as the general match and unlimited default. An experiment at only three match scores provides limited evidence about other scores.

| Setting | Historical RMSE | Shared RMSE | 95% interval for shared minus historical | Production RMSE |
| --- | ---: | ---: | ---: | ---: |
| Unlimited, both on | 0.02951 | 0.02753 | [−0.00293, −0.00101] | 0.02648 |
| Unlimited, both off | 0.02698 | 0.02716 | [−0.00070, +0.00107] | 0.02540 |
| 2-away / 4-away | 0.08253 | 0.05435 | [−0.03030, −0.02582] | 0.08253 |
| 5-away / 3-away | 0.03109 | 0.03458 | [+0.00254, +0.00445] | 0.03109 |
| 3-away / 7-away | 0.04684 | 0.04395 | [−0.00536, −0.00034] | 0.04684 |

Across all five settings, the original shared candidate changed RMSE from 0.04811 to 0.03893, with a paired 95% difference interval of [−0.01022, −0.00810]. At 3-away/7-away its contact RMSE improved from 0.04907 to 0.04331 while race RMSE increased from 0.03441 to 0.04688. At 5-away/3-away both contact and race regressed. The production column uses the calibrated unlimited law and the historical match law. [All five settings and subgroup results](artifacts_janowski_life/independent_audit.json)

## Unlimited test results

The 4,000 held-out turns come from 1,359 sampled games. The overall unlimited result averages the two settings equally. The both-on and both-off rollout vig and forecasts agree on all 698 pure races in this sample, so they contribute 698 distinct sampled race visits.

| Cohort | Turns per setting | Historical RMSE | Unlimited calibration RMSE | 95% interval for difference |
| --- | ---: | ---: | ---: | ---: |
| Both settings equally weighted | 4,000 | 0.02827 | 0.02595 | [−0.00294, −0.00170] |
| Both on | 4,000 | 0.02951 | 0.02648 | [−0.00366, −0.00239] |
| Both off | 4,000 | 0.02698 | 0.02540 | [−0.00219, −0.00096] |
| Contact, both settings | 3,302 | 0.03035 | 0.02795 | [−0.00305, −0.00177] |
| Pure race | 698 | 0.01497 | 0.01275 | [−0.00480, +0.00045] |
| Pure race, p < 15 | 64 | 0.03215 | 0.02176 | [−0.02296, +0.00261] |
| Pure race, 15 ≤ p < 60 | 486 | 0.01244 | 0.01206 | [−0.00274, +0.00173] |
| Pure race, p ≥ 60 | 148 | 0.01008 | 0.00923 | [−0.00277, +0.00141] |

The largest numerical gain was in short races. The race-only interval on this held-out panel includes zero. Validation favored the calibrated race curve for both rules on (328 races, 0.02353 → 0.01612) and both off (150 races, 0.02185 → 0.01015). The fit trained only on both-on had similar test scores, with 0.02601 across settings and 0.01277 for pure races. With both on, no-double equity RMSE went from 0.05092 to 0.04836 and ordinary legal take equity RMSE from 0.10586 to 0.09700. With both off the corresponding changes were 0.04861 to 0.04747 and 0.10589 to 0.09696. [Unlimited scores, parameter locks and intervals](artifacts_janowski_life/unlimited_test.json)

## Independent checks

After fixing the production curve, we drew 1,600 of the 4,097 remaining eligible pure-race visits from the two independent source-game pools, excluding the 480 visits already scored there. All 640 source-game seeds were disjoint from the 6,400 source games used for training, validation and primary testing. The new sample represented 380 games and 1,598 distinct states. Three visits happened to repeat a state from the primary study. Parallelizor ran four paired 144-trial replicates per state and rule setting using the bounded reference engine.

| Fresh race cohort, both unlimited settings | Visits | Historical RMSE | Calibrated RMSE | Paired 95% interval for difference |
| --- | ---: | ---: | ---: | ---: |
| All races | 1,600 | 0.01623 | 0.01303 | [−0.00555, −0.00084] |
| p < 15 | 200 | 0.03190 | 0.02098 | [−0.02079, −0.00092] |
| 15 ≤ p < 60 | 1,092 | 0.01232 | 0.01178 | [−0.00191, +0.00090] |
| p ≥ 60 | 308 | 0.01302 | 0.01018 | [−0.00456, −0.00078] |

Taken separately, both-on RMSE fell from 0.0162293 to 0.0130254 and both-off from 0.0162293 to 0.0130256. The independent panel supports using the fitted curve throughout unlimited races. The improvement was clearest below 15 and above 60 average pips. [Fresh rollout manifest](artifacts_janowski_life/race_confirmation_manifest.json) · [Draw, subgroup and uncertainty audit](artifacts_janowski_life/confirmation.json)

Two earlier both-on panels, 384 and 96 natural turns, came from games outside all three main splits. Their S11R2 reference rollouts predate the current probability bounds. Across the 480 visits (318 sampled games), overall RMSE fell from 0.02962 to 0.02734, with a paired 95% difference interval of [−0.00457, +0.00005]. Among the 78 races it fell from 0.01191 to 0.00933 [−0.00587, +0.00001]. On the main 20,000 cases the native production defaults reproduced explicit calibrated unlimited and historical match branches within 0.00000024, with identical double, take and beaver decisions. [Independent panels and native parity](artifacts_janowski_life/confirmation.json)

In a separate exhaustive diagnostic over 1,458 tiny bearoffs with one or two checkers per side, wrong offer decisions fell from 132 to 51 and cubeful equity RMSE from 0.09450 to 0.08068. Maximum offer regret increased from 0.38889 to 0.56481. The canonical 7-versus-6 pip position illustrates the limitation. Exact no-double is 0.25463 and double/take is 0.18519. The fitted model evaluates them at 0.30982 and 0.43622 and therefore doubles. With exact cubeless probabilities those two branches require cube-life indices of 0.00712 and 0.85505. One index cannot reproduce both branch values on that board. [Exact positions, decisions and branch values](artifacts_janowski_life/confirmation.json)

## Reproduction

Run from the bgsage repository with a release engine build and the S11R3 checker weights. `BUILD` is the directory containing the Python extension. The archived rollout labels preserve the original S11R2 reference policy.

```sh
python experiments/cube_vig/archive_rule_transfer.py replay --output logs/cube_vig_rule_transfer
python experiments/cube_vig/fit_janowski_life.py fit --build BUILD
python experiments/cube_vig/fit_janowski_life.py joint --build BUILD
python experiments/cube_vig/fit_janowski_life.py test --build BUILD
python experiments/cube_vig/fit_janowski_life.py unlimited --build BUILD
python experiments/cube_vig/janowski_fit_audit.py prepare --build BUILD
python experiments/cube_vig/janowski_fit_audit.py score --build BUILD
python experiments/cube_vig/confirm_janowski_life.py --build BUILD --verify-default --fresh experiments/cube_vig/artifacts_janowski_life/race_confirmation.jsonl.gz
```
