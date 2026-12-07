# Perspective and the cube decision at 1P

On an unlimited nonterminal board, the previous mover's equity equals the negative of the next roller's equity after the roller's best legal cube action. At fixed probabilities and cube life, reversing the player, cube owner and five outcome probabilities makes the Janowski continuation with an unchanged cube antisymmetric. The roller's optimal value can exceed that no-double value. Janowski's *Take-Points in Money Games*, equations (5)–(7) and Appendix 7 example 7-1a, uses the different ownership-state equities to compare available cube actions.

## Engine correction verified December 7, 2026

The engine now evaluates the next roller's legal cube actions using the probabilities already selected for the checker play. It swaps the relative owner and match scores and returns the result from the mover's perspective. Finished games settle immediately. On game 327, turn 5, both the 1P public checker call and standalone post-move analysis returned −0.982134, equal to minus the next roller's double/take equity. The original no-double branch was +0.708253 for the roller. [Native conversion](../../cpp/src/cube.cpp) · [Regression cases](../../tests/test_checker_cube_symmetry.py)

A replay through the compiled scorer using the frozen parent probabilities reproduced the corrected benchmark column below. All 23,286 endpoints were nonterminal. Mover equity decreased by more than 0.000001 on 1,148 endpoints, including 550 standard-game endpoints. Every mover-owned endpoint agreed with its previous value within rounding. This comparison measures the cube decision at fixed probabilities. The parent and endpoint network-selection conventions are the same as in the archived build.

## Public checker and cube calls on ordinary played positions

The 15,982 positions are played occurrences from the 408 standard-start self-play games in the [population audit](POPULATION.md). The local application engine binary matched the frozen Stage 11R2 binary. Flipping the board and relative owner, inverting win probability and exchanging the win/loss gammon and backgammon probabilities gave a maximum absolute no-double sign discrepancy of **0.00000054** across the corpus with inputs held fixed.

The archived 1P checker scorer used the previous mover's Janowski equity directly. When the opponent's immediate decision was enabled at the same probabilities, the opponent gained on **771/15,982** positions, including 565 doubles taken and 206 doubles passed. The adjustment exceeded 0.05 on 553 positions. It strictly changed the predicted best play on 25 of 13,270 nonforced decisions. On game 327, turn 5, the checker play was valued at −0.70825; the opponent could double for an effective +0.98213. [Checker scorer](../../python/bgsage/analyzer.py) · [Cube decision](../../cpp/src/cube.cpp) · [All positions and legal candidates](artifacts/cube_vig_population/perspective_population.json)

Checker candidates use the neural network selected by the parent. The next roller's cube call selects from the resulting board. These picked different sets of weights on **4,744/15,982** positions (29.68%). Their mean absolute difference in no-double equity was 0.02582 on the affected subset. The maximum was 0.95591 in game 357 on turn 49. The opponent was certain to bear off the last checker for an ordinary gammon, guaranteeing mover equity −2. The parent contact network gave −2.96071 and the endpoint race network gave −2.00480. Both gave an impossible backgammon nonzero probability; applying the known outcome constraint to these 100%-gammon-loss predictions gives −2. The routing comparison concerns the 1P probabilities supplied to the cube formula. Separate-network routing is a deliberate checker-scoring convention. [Public-call replay](perspective_population.py)

## Error against archived rollouts

These are the historical held-out unlimited checker endpoints with full-rollout targets, weighted equally per parent. Ordinary unlimited denotes the selected standard-game rows. The subsequent [pre-roll population benchmark](PREROLL_MODELS.md) evaluates randomly drawn turns separately. The comparison below holds the parent-selected input probabilities and current Janowski life fixed. Both columns predict the same target, rollout cubeful equity less rollout cubeless equity.

| Historical subset | Endpoints | Vig RMSE, previous checker | Vig RMSE, with opponent's option | Final cubeful RMSE, previous checker | Final cubeful RMSE, with option |
|---|---:|---:|---:|---:|---:|
| All unlimited | 23,286 | 0.04256 | 0.03800 | 0.06130 | 0.05731 |
| Standard unlimited | 6,056 | 0.04037 | 0.03146 | 0.06719 | 0.06081 |

On all unlimited endpoints, the RMSE reduction was 0.00456 (paired 95% cluster interval 0.00235–0.00775). On standard unlimited the reduction was 0.00892 (0.00605–0.01188). Across all unlimited endpoints, the change in mover equity averaged −0.11422 on the subset where the opponent chose to double. Both previously illustrated extreme positions stayed no-double with either their 1P or rollout probabilities. [Full results](artifacts/cube_vig/perspective_timing.json) · [Reproduction](perspective_timing.py)

A second comparison held the previously fitted per-network life constants fixed and used board-valid probabilities in pure races, with the same output constraints in both conditions. Enabling the opponent's option reduced all-unlimited checker vig RMSE from **0.02638 to 0.02531** and standard unlimited from **0.03129 to 0.02794**. This experiment froze the inferred x for the position across the no-double and accepted-double calculations. For the production life formula, using endpoint-network probabilities in both CL and CF after accounting for the opponent's option changed all-unlimited vig RMSE from 0.03800 to 0.03803, while assembled cubeful RMSE improved from 0.05731 to 0.05525. This isolates much of the routing effect in the underlying position evaluation. [Frozen-life results](artifacts/cube_vig/perspective_frozen_life.json) · [Routing results](artifacts/cube_vig/perspective_routing.json)

There were 105 exact state matches between a full checker rollout and a separately recorded full cube rollout in the raw standard archive. The checker equity's mean absolute difference from minus the next roller's optimal rollout equity was **0.00247**. Its difference from minus no-double averaged **0.02489**. In game 41 the next roller's continuation was +0.69663 and a redouble could cash for +1. The separately stored checker rollout returned exactly −1. Records can share seeds and finite-rollout noise. These 105 selected pairs check the meaning of the labels. They have no role in estimating frequency of cube actions in ordinary play. [Matched rollouts](artifacts/cube_vig/perspective_archive_pairs.json) · [Reproduction](perspective_archive_pairs.py)

For a single-valued position evaluator, both entry points can use one set of endpoint probabilities and the same legal next-roller decision, expressed in opposite perspectives. A branch model can then be trained on no-double and accepted-double targets and tested on the resulting optimal equity. The observed ranking changes are 1P predictions; their impact on playing strength has not been tested.

## Reproducing the pre-fix audit

Run these commands from the engine checkout in a dedicated PowerShell process. The experiment's existing build-directory setting selects both the frozen native module and its Python wrapper.

```powershell
$env:BGSAGE_BUILD_DIR = (Resolve-Path 'logs/cube_vig/legacy_wrapper/python').Path
python -B experiments/cube_vig/verify_features.py
python -B experiments/cube_vig/perspective_population.py
```

The snapshot uses the Python package from engine commit `74f0042ea4d00b2800009ff03fd66f1ba21016d9`. Its committed `analyzer.py` last changed at `d37cb57f33e724940c95249e81e32d94bb12ca3e` and has LF SHA-256 `66246e3dd49ca9536ada7b161a7a0e07a7f1a2398aff75ba27f5d2641d903010`. The recorded run also had eight lines of local `truncate_at_race` rollout-option changes. Restoring those five insertions and the original CRLF line endings exactly reproduces the recorded analyzer SHA-256, `82f0e3c85436042db3ab1c05d3979943991cc5c3e67330b74b1505befc5e013f`. Both versions use the same 1P checker calculation. The snapshot includes the exact recorded wrapper and native binary, with the original weights and bearoff database. [Snapshot provenance](artifacts/cube_vig/legacy_wrapper/provenance.json) · [Native and weight checksums](artifacts/cube_vig/features.provenance.json)

A replay in a separate output directory reproduced all 150 public parity comparisons and the full 15,982-position audit JSON byte for byte. Its SHA-256 is `bbbef4a23534dadcb6fad00746c3768dbb9162d3e05b48eb83d26c3c57470f44`. [Frozen audit](artifacts/cube_vig_population/perspective_population.json)
