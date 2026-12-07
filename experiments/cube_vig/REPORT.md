# Approximating the 1P cube vig

The learned Janowski cube-life index and the small board neural network each reduced held-out vig RMSE by about **30%**. They were effectively tied on vig. The neural network had the lowest error on the final cubeful equity assembled from the unchanged 1P cubeless estimate. Three held-out specialist families supply 62.8% of the benchmark's decision weight. Ordinary unlimited results and pure races warrant separate attention.

The scores in this report use an archive selected for close decisions and specialist positions. Three backgame collections alone make up 62.8% of held-out weight. Use the [pre-roll population benchmark and independent model comparison](PREROLL_MODELS.md) for the ordinary unlimited-play objective.

The [1P perspective audit](PERSPECTIVE.md) isolates how the next roller's immediate cube option and the choice of checker network affect these errors.

## Held-out comparison

An equity unit is one active cube. Lower values are better. The intervals measure the reduction in vig RMSE from current 1P, using 3,000 paired bootstrap samples of entire games, matches or specialist families. Each parent decision has total weight one, divided across its retained checker moves or cube branches.

| Estimator | Vig RMSE | Vig MAE | Reduction in vig RMSE | 95% interval for reduction | Final cubeful RMSE |
|---|---:|---:|---:|---:|---:|
| Current 1P Janowski | 0.04566 | 0.02865 | Reference | — | 0.06374 |
| Learned Janowski cube life | **0.03185** | **0.01534** | 30.2% | +0.00392 to +0.01771 | 0.05362 |
| Board neural network | 0.03189 | 0.01562 | 30.2% | +0.00170 to +0.01920 | **0.05288** |
| Similar-position residual | 0.03548 | 0.01668 | 22.3% | +0.00212 to +0.01311 | 0.05542 |
| Higgins linear jump model | 0.04394 | 0.03022 | 3.8% | −0.01159 to +0.01014 | 0.06247 |

The board net's vig RMSE minus learned life's was 0.00004, with a paired 95% interval from −0.00211 to +0.00569. The net's 17.0% reduction in final cubeful RMSE is its clearest practical result. Individual intervals are pointwise and conditioned on these fitted models. With only three independently held-out specialist families, the benchmark gives limited precision about performance on future families.

![Held-out gain with paired 95% cluster intervals and RMSE for game archives, specialist families and pure races](comparison.png)

### Where the results change

| Held-out positions | Rows | Current 1P | Learned life | Board net | Similar positions | Jump |
|---|---:|---:|---:|---:|---:|---:|
| Standard unlimited | 6,156 | 0.04195 | 0.03571 | 0.03575 | **0.03561** | 0.04429 |
| Paskogammon unlimited | 1,069 | 0.04890 | 0.03730 | 0.03894 | **0.03567** | 0.04533 |
| Five-point match | 7,146 | 0.03796 | **0.02693** | 0.03396 | 0.03379 | 0.03931 |
| Held-out specialist families | 16,855 | 0.04846 | 0.03192 | **0.02983** | 0.03593 | 0.04509 |
| Pure races across sources | 3,194 | **0.02178** | 0.04399 | 0.04547 | 0.04420 | 0.04511 |
| Contact across sources | 28,032 | 0.04727 | 0.03048 | **0.03032** | 0.03456 | 0.04383 |
| Checker rows independently verified in every batch | 15,855 | 0.04300 | 0.02685 | **0.02372** | 0.02715 | 0.04139 |

The first four rows partition the benchmark. The other three rows describe overlapping subsets. In the ordinary unlimited sample, the paired 95% interval for learned life's gain includes zero. The existing model remains competitive in some positions.

**Pure races reveal a conflict between the two accuracy goals.** A 1P network can assign probability to a physically impossible backgammon. For example, a nearly lost race can have 1P cubeless equity close to −3 when the player can lose at most a gammon. If rollout vig is near zero, simply adding zero preserves the erroneous equity. Correcting it to −2 increases the apparent vig error. With the fixed 1P base and the specified bounds, even an oracle that knows the held-out vig has race RMSE of at least **0.0410**. The unmodified baseline's 0.02178 is below that floor because it can exceed those bounds. On final race cubeful equity, current 1P scored 0.05232, learned life 0.03164, the board net 0.03193 and the similar-position model 0.02996. This makes correcting the impossible outcome probabilities in the cubeless evaluator a separate research question.

Applying the same bounds to both race formulas isolates what was learned. These are the same 3,194 held-out rows and the same saved fit. The before-bounds comparison still constrains the learned life index to [0,1].

| Pure-race vig RMSE | Current pip-count life index | Learned life index |
|---|---:|---:|
| Before final payout and ownership bounds | 0.02178 | **0.01615** |
| After the same final bounds | 0.04636 | **0.04399** |

One held-out position (`standard/e9ebb3968ac04b6fad61503a9afa4124/checker/c82b2b8bde62b5cd`) illustrates the difference. The 1P estimate assigned 86.45% probability to losing a backgammon in a race where that outcome was impossible. Its cubeless equity was −2.86454. Both rollout equities were −2.00000, so reference vig was zero. Raising the final 1P equity to the −2 payout floor contributes +0.86454 to the reported correction, all of it attributable to the cubeless input error.

### Pure races with board-valid cubeless inputs

Applying the board constraints to the five 1P outcome probabilities first fixes the example above. Its impossible backgammon loss drops from 86.45% to zero while its gammon loss stays at 100%. Cubeless equity and both Janowski cubeful estimates are then exactly −2, with zero vig.

We replayed the same 3,194 held-out pure races with the saved fits, original root weights and unchanged rollout targets. We enforced the outcome hierarchy, removed gammon and backgammon losses once the losing side had borne off a checker, and removed backgammon losses once that side had cleared the opponent’s home board in a pure race. The same restrictions apply to wins from the other perspective. All 1P-derived inputs, including the dead and live cube values and score-aware match equity, were recomputed. The projection changed at least one probability by more than 1e−7 on 542 rows. Cubeless RMSE fell from **0.04855 to 0.02607**.

| Saved estimator on corrected race inputs | Vig RMSE | Final cubeful RMSE |
|---|---:|---:|
| Current pip-count cube life | 0.02178 | 0.03258 |
| Learned cube life | **0.01614** | 0.03166 |
| Board neural network | 0.01982 | 0.03196 |
| Similar-position residual | 0.01671 | **0.02997** |
| Higgins linear jump model | 0.01898 | 0.03121 |

For both cube-life formulas, applying the final payout bounds on top of corrected inputs changes race vig RMSE by less than 1e−8. The learned index reduces vig RMSE by 25.9% relative to the pip-count index under identical input and output rules. These results measure the effect of an input correction using the original fits. The public 1P path still uses the original inputs. Sage’s native board-clamping helper is already used by deeper evaluation and rollout paths. [Reproduce the comparison](bounded_races.py) · [Scores and example](artifacts/cube_vig/bounded_races.json) · [Native board rules](../../cpp/include/bgbot/strategy.h)

## Constant cube life by production network

A fixed life index per distinct contact network reduced held-out cube-vig RMSE by **32.4%**, from **0.04566 to 0.03085**. The model uses a separately fitted constant between 0 and 1 for each of the 20 distinct contact weight files. The production pip-count formula handles all 3,194 held-out pure races. The fit used only training data, with no hyperparameters chosen on validation. Each parent decision contributes one unit of weight, divided among its candidates. Primary scores use the board-valid 1P race probabilities from the pure-race study above.

| Model | Validation vig RMSE | Held-out vig RMSE | Held-out vig MAE | Held-out cubeful RMSE |
|---|---:|---:|---:|---:|
| Current Janowski, contact x = 0.68 | 0.06306 | 0.04566 | 0.02865 | 0.06262 |
| One contact constant, x = 0.81107 | 0.05454 | 0.03233 | 0.01859 | 0.05466 |
| One constant per distinct contact network | 0.05589 | 0.03085 | 0.01784 | 0.05400 |
| One constant per nominal contact slot | 0.05588 | 0.03085 | 0.01783 | 0.05399 |
| Learned position-dependent life | 0.04452 | 0.02954 | 0.01507 | 0.05362 |
| Board neural network | 0.03923 | 0.02958 | 0.01535 | 0.05288 |

The 95% paired cluster interval for the reduction from current Janowski was +0.00345 to +0.02263. Fitting one constant across contact positions already gave 90% of the observed RMSE reduction. The further reduction from per-network constants was 0.00147 on test, with a 95% interval of -0.00125 to +0.00329. The single fitted constant also scored better than network constants on the validation partition, whose specialist mix differs. On held-out specialist families, per-network constants scored 0.02845, compared with 0.03192 for position-dependent life. In ordinary unlimited play the corresponding scores were 0.03248 and 0.02500, and in five-point matches they were 0.03658 and 0.02481.

### Optimal training constants

The pair is ordered from the perspective of the player used for neural evaluation. For pre-roll probabilities this is the previous mover on the flipped board. For checker candidates Sage selects the network from the parent board. The native routing was verified by evaluating the chosen weight file or bearoff database directly and reproducing all five frozen probabilities on every one of the 145,835 rows.

| Evaluated player / opponent | Racing | Attacking | Priming | Anchoring |
|---|---:|---:|---:|---:|
| Racing | 0.76579 | 0.83271 | 0.80813 | 0.67816 |
| Attacking | 0.68935 | 0.81024 | 0.78276 | 0.73966 |
| Priming | 0.72213 | 0.79509 | 0.83759 | 0.83759 |
| Anchoring | 0.77229 | 0.85758 | 0.83759 | 0.83759 |

| Specialist | Fitted index | Contact training decisions |
|---|---:|---:|
| Deep backgame | 0.86049 | 2,471 |
| Middle backgame | 0.85339 | 123 |
| Double backgame | 0.73688 | 2,365 |
| P3 | 0.82960 | 726 |
| Containment | 0.76021 | 338 |
| Snake | 0.80439 | 1,581 |
| Massive backgame | 0.87774 | 1,050 |

The four priming/anchoring pairs share the same weight file and fitted life of 0.83759. Fitting their nominal game-plan slots separately gives 0.78287 for priming/priming, 0.76322 for priming/anchoring, 0.87965 for anchoring/priming and 0.81958 for anchoring/anchoring. The last estimate comes from six training decisions and has no test observations. Splitting the four slots moved overall held-out vig RMSE from 0.03085255 to 0.03085248.

For each network the fitted constant globally minimizes weighted squared vig error after applying the benchmark's payout and ownership constraints to the interpolated equity. All 20 training optima were unique. The fit included 75,076 contact rows from 14,719 training decisions. A pure-race endpoint keeps the current pip-count rule even if its parent supplied contact-network probabilities. Bearoff lookups also keep that race rule. Replaying the original production race probabilities gave 0.03085278 held-out vig RMSE for the new model, compared with 0.03085255 using board-valid race probabilities. Both round to 0.03085. On the two outlier boards below, the new network constants give vig +0.14972 for the snake and +0.14389 for the massive backgame.

[Full-precision fitted constants](artifacts/cube_vig/network_life_fit.json) · [Benchmark and validation scores](artifacts/cube_vig/network_life_scores.json) · [Network routing audit](artifacts/cube_vig/network_routes.json) · [Training and inference](network_life.py)

## What was measured

For each row, truth is **rollout cubeful equity minus rollout cubeless equity**. The prediction is **estimated cubeful equity minus production 1P cubeless equity**. Training a model directly on rollout cubeful equity would also reward it for correcting unrelated 1P cubeless errors. Both errors are reported separately here.

| Partition | Rows | Parent decisions | Independent split groups |
|---|---:|---:|---:|
| Training | 83,785 | 16,295 | 418 |
| Validation | 30,824 | 6,881 | 100 |
| Benchmark | 31,226 | 6,580 | 126 |

The 145,835 records cover historical standard unlimited and Paskogammon games, five-point matches, and 14 specialist families. The test holds out entire games or matches and the 5–1 backgame, 5–2 backgame and massive-backgame families. Physical parent and endpoint boards, including their flipped representations, are disjoint across partitions. Of the 6,580 benchmark decisions, 6,047 are checker decisions and 533 are cube decisions. No-double and eligible double/take continuations share the cube decision's weight. Neither double/pass nor a forced beaver is treated as an ordinary take.

The broad sources preferentially rolled close decisions. Specialist references use different generations of Sage and emphasize selected difficult positions. All labels describe rollout policies with finite sampling and variance reduction. In particular, cube branches share a cubeless probability estimate. For double/take this is a common base, rather than an independently simulated cubeless counterfactual for the new ownership. Some archived scalar cubeless estimates also differ from their public probability vectors after bearoff substitution or clamping. The original unlimited scalar is preserved when available. Match rows use MET-weighted cubeless match-winning chance normalized to the same active cube as the cubeful label. In matches the deployable base is this score-aware quantity, which differs from the ordinary cubeless scalar exposed on a checker result. [Archive audit](DATA.md)

Before final fitting, source-level checks corrected 13 Paskogammon roots whose saved probabilities came from a different reroll, and excluded 468 checker means with an identifiable shallow constituent batch and two already-settled positions. The same split assignments, fitting grids and selection criterion were used after these corrections. Batch-level provenance was recoverable for 71,476 retained checker rows. The other historical checker references rely on their archival evaluation-level metadata. Stored labels were kept unclipped, including finite-policy and simulation excursions beyond minimax bounds. The primary score uses all qualified rows. On the subset whose references fall inside the physical payout interval to 0.01, the learned-life and neural RMSEs were 0.03181 and 0.03185.

## Four estimators

1. **Learn a bounded Janowski life index.** Boosted regression trees predict a position-specific index in [0,1] from 1P outcomes, cube state, score, pips, game plans and board summaries. Training weights the squared loss by the squared live/dead spread, so a position with indistinguishable endpoints contributes almost no information about the index. A small prior toward the native index keeps the fit defined at zero spread. Validation selected 190 stages with seven leaves per tree. The routine applies the full payout and ownership constraints to the resulting equity.
2. **Model market loss with jump volatility.** The implementation uses the piecewise-linear approximation in Appendix 1, with one effective volatility supplying the local and remote jump sizes. The study fitted a global value and shrunken values by game-plan pair, optionally subdivided by pips. It also evaluated the opponent's immediate cube response after a checker play. Validation selected that response and game-plan-pair volatilities from 0 to 0.08. It retained the bounded native match estimate. The paper covers unlimited play. Its nonlinear model and independently measured two-roll local volatility were outside the four fitted estimators. The linear implementation was cross-checked against the author's original code. [Higgins, 2012](https://arxiv.org/abs/1203.5692) · [Jump model](jump_model.py)
3. **Predict a vig correction with a small board neural net.** The network receives the native 244 board features and 46 1P position and cube features. It learns the residual on the current Janowski vig with two dense hidden layers, followed by payout and option-sign constraints. Validation selected hidden widths 48 and 24 and epoch two. Training used only rollout vig as the target.
4. **Estimate the correction from similar rolled positions.** A distance-weighted average of training residuals corrects native Janowski. The lookup separates cube ownership, score mode, timing, Crawford and centered Jacoby. Neighbor distance uses 1P outcomes, pips and equity summaries. The correction shrinks when matches are sparse or distant. Validation selected 48 neighbors and shrinkage one. [Fitting implementations](models.py)

**Constant versus varying jump volatility.** The best constant-volatility control used 0.01 and scored **0.04235** on held-out vig, ahead of the selected position-dependent model's **0.04394**. The paired 95% interval for conditioned minus constant RMSE was −0.00087 to +0.00241. This benchmark offers no clear evidence that the tested plan-based volatility parametrization improves on a constant. The fitted quantities are effective parameters for this linear approximation, target and sampling mix. They should not be interpreted as measured physical jump sizes. Native Janowski plus the same immediate opponent cube response and payout bounds scored 0.04420. Applying only the bounds to native Janowski scored 0.04718.

### Distribution of the fitted cube-life index

The saved trees produced a median index of 0.756 on 83,785 training rows (middle 50% 0.658–0.840) and 0.781 on 31,226 held-out rows (0.696–0.838). Both distributions peak in the 0.80–0.85 bin. At the bounds, 1.87% of training weight received exactly zero and 4.20% exactly one. The corresponding held-out proportions were 0.32% and 2.93%.

![Histogram of the learned cube-life index, training and held-out positions](cube_life_histogram.png)

The top panel shows every prediction. The detail panels require the two bounded endpoint equities to differ by more than one millionth of a cube unit. In those positions, median contact/race indices were 0.785/0.637 on training and 0.798/0.622 on held-out data. Each root shares one unit of weight among its rows, with percentages normalized within each panel and split. Race inputs use the board-valid probabilities from the follow-up. The archive mixes differ across splits, and the fitted index is a model parameter for matching vig against rollout references. [Bin counts by weight and descriptive statistics](artifacts/cube_vig/cube_life_distribution.json) · [Plotting script](plot_cube_life.py)

## What drives cube vig

- **Cube access has a large effect on the same board.** Among paired unlimited training branches, exchanging a centered cube for opponent ownership reduced the roller's vig by an average 0.344 per active cube after stake normalization (452 paired boards). Exchanging a player-owned cube for opponent ownership reduced it by 0.306 (131 pairs). The held-out mean vig was +0.118 with player ownership, −0.121 with opponent ownership and −0.017 with a centered cube.
- **Win chances alone leave much of the variation unexplained.** Fixed-capacity diagnostic trees on validation had vig RMSE 0.1864 using win chance alone, 0.1447 after adding gammon/backgammon probabilities, 0.0644 after adding cube rights, rules, score and timing, and 0.0597 after adding race and pip counts. Game-plan and structural indicators raised it to 0.0623 in this particular nested fit. These are predictive associations whose sizes depend on the order of adding features.
- **A game-plan label by itself misses important variation.** On standard unlimited training data, the best single index under the vig loss was 0.924 for centered cubes, 0.701 for player-owned and 0.725 for opponent-owned. Within player-owned positions it ranged from 0.647 for attacking to 0.791 for priming. These are descriptive fits on selected positions, with different mixes of probabilities and cube timing. They are not general replacement constants. [Development diagnostics](artifacts/cube_vig/drivers.json)
- **Jacoby changes the base of the interpolation.** On centered Jacoby training positions, mean absolute vig was 0.226. The mean absolute difference between full cubeless equity and the Jacoby dead endpoint was 0.118. Removing gammons on a dead centered cube and valuing the opportunity to activate them can offset one another. [Jacoby and timing diagnostics](artifacts/cube_vig/bounds_train.json)

## Limits on equity and vig

For an unrestricted unlimited game, either player can keep the cube down and pass any offered double, so minimax expected cubeful equity per current cube lies in **[−3,+3]**. On a centered Jacoby cube the same argument gives **[−1,+1]**. Borne-off checkers and physically impossible backgammons tighten the two sides separately. In a match the legal point awards are converted through the MET. Subtract the chosen cubeless base from each endpoint to get the permitted vig interval. The owner can decline to exercise the cube, so owned-cube vig has a sign relative to ideal cubeless play. The experiment enforces that sign against the supplied 1P estimate wherever consistent with the payout bounds. All four new estimators had **zero per-position bound violations** on test. The native comparator had 65.

The dead/live interval is a stronger modeling restriction than the rules imply. For example, with no gammons and centered win probability 50%, both Janowski endpoints are zero. Suppose after a forced no-double the probability moves equally often to 20% or 80%, the opponent has the only remaining doubling opportunity, and the game then resolves. On the adverse branch the opponent cashes for −1. On the favorable branch they keep the cube down and the roller's equity is +0.6. The true continuation is **−0.2**, outside the zero-width Janowski interval. In this benchmark 5.11% of root-weighted test observations lay more than 0.001 outside the envelope derived using their own rollout probabilities. Shape, rollout policy, sampling error and probability processing can all contribute. [Bounds and native parity](BOUNDS.md)

## How far the rollout vig lies outside the dead/live interval

On the 31,226 held-out rows, **3.83% of benchmark weight** was more than 0.005 equity units outside the dead/live interval, covering 1,734 rows and 408 parent decisions. These are distances beyond the nearer endpoint, in units of the current cube. Both endpoints in the primary comparison use the same five rollout probabilities. Subtracting the same rollout cubeless equity from the two endpoints and from rollout cubeful equity preserves the distances. The comparison isolates the shape of the interpolation as far as the saved rollout estimates allow.

| Distance exceeded | Held-out rows | Distinct parent decisions | Share of all benchmark weight |
|---|---:|---:|---:|
| 0.000001 | 3,110 | 732 | 6.97% |
| 0.001 | 2,202 | 548 | 5.11% |
| 0.005 | 1,734 | 408 | 3.83% |
| 0.010 | 1,377 | 321 | 2.91% |
| 0.025 | 694 | 161 | 1.47% |
| 0.050 | 184 | 45 | 0.35% |
| 0.100 | 18 | 9 | 0.058% |
| 0.200 | 4 | 1 | 0.015% |

Each parent has one unit of weight across its retained branches or checker candidates. Of the outside weight (gap >0.000001), 55.0% exceeded 0.005. The median gap among those outside was 0.00686, the mean 0.01485, the 90th percentile 0.03994 and the 99th percentile 0.08569. Among gaps exceeding 0.005, the median was 0.01976. Upper and lower exits both occurred: 1.84% of all weight was more than 0.005 above the upper endpoint and 2.00% more than 0.005 below the lower endpoint.

| Held-out subset | Share exceeding 0.005 | Share exceeding 0.05 |
|---|---:|---:|
| Centered, active five-point match | 29.89% | 5.42% |
| Centered, unlimited | 11.87% | 0.72% |
| Player owns, all rules | 1.02% | 0.12% |
| Opponent owns, all rules | 0.95% | 0.04% |
| Pure races, all rules | 0.68% | 0.00% |
| Checker rows with complete raw rollout batches | 2.36% | 0.18% |

Of 184 rows beyond 0.05, 169 were centered. There were 112 such rows from 18 centered match decisions and 57 from 19 centered unlimited decisions. Owned cubes contributed the other 15. Pure races had no held-out miss beyond 0.05. Of the fully batch-verified checker cases whose reference CF was also within legal payout bounds, 17 rows from 11 decisions still exceeded 0.05. In this diagnostic an active cube has nonzero width between the final per-position hard bounds (tolerance 0.000001).

**Largest held-out example.** On a centered Jacoby massive-backgame checker position, rollout CL was +0.1490. The Janowski dead and live CF endpoints were +0.3046 and +0.3002. They allow vig from **+0.1512 to +0.1557**. The observed rollout vig was **+0.4306** (CF +0.5796), exceeding the interval by **0.2749** while remaining within the legal payout range. The conditional result survived inspection of the four independently seeded 1,296-trial batches. Their excesses over their respective intervals were +0.2814, +0.2844, +0.2662 and +0.2678. Four different checker candidates from this one parent account for all four held-out rows beyond 0.20. A separate batch-verified root missed on the low side by 0.0796, with all four batches below their endpoints. These checks show repeatability under the saved policies; optimal-play equity and individual significance for every threshold crossing remain unknown. [Paired batch evidence](artifacts/cube_vig/verified_interval_exit_batches.json)

**Archive composition matters.** At the same 0.005 cutoff the training and validation rates were 8.65% and 15.58%. At 0.05 they were 4.17% and 7.37%. Snake supplied about 90% of the training weight beyond 0.05 and containment about 97% of the validation weight beyond 0.05. Some large empirical departures also exceed genuine payout bounds. One centered Jacoby reference averaged −1.120 against the −1 minimax floor, and all 18 constituent batches were below −1. Such a result can reflect the trial policy or variance correction. It gives no reason to remove the physical bound. [Quality audit](artifacts/cube_vig/interval_exit_quality.json)

**Relevance to the 1P estimator.** Using the actual 1P vig interval, with board-valid inputs for pure races, 5.51% exceeded 0.005 and 0.92% exceeded 0.05. This comparison includes 1P probability error. As a separate diagnostic, allowing the saved board network to predict beyond that interval improved vig RMSE from 0.07855 to 0.07601 on the retrospectively selected rows whose rollout-based gap exceeded 0.005. On the entire held-out benchmark, its RMSE was 0.02958 with the extra freedom and 0.02954 when clipped to the Janowski interval, with the same physical bounds in both cases. The paired 95% interval for restricted minus unrestricted RMSE was −0.00013 to +0.00003. These data support testing a correction conditioned on cube ownership, score and timing, particularly for centered contact positions. They do not establish an aggregate benefit from allowing every prediction outside the interval. [Full statistics](artifacts/cube_vig/envelope_excess.json) · [Analysis script](envelope_excess.py)

### Positions with the largest gaps

Across all 145,835 rows, the maximum gap was **+0.41835** on a training position from the snake family. Black is on roll and all equities refer to White. The rollout gave White +0.08179 cubeless and +0.73433 cubeful, for a vig of +0.65255. Using the same rollout probabilities, the dead/live vig interval was [+0.13259, +0.23420]. Each of the four distinct 1,296-trial batches exceeded its own upper endpoint, by 0.40570, 0.39533, 0.44027 and 0.43210. The supplemental candidate log duplicates those four batches. White wins 65.80% of games and loses a gammon or backgammon in 29.33% of all games. On a centered Jacoby cube the dead endpoint values every win or loss as a single, giving 2 × 0.65799 − 1 = +0.31598. The live endpoint is even lower, at +0.21438.

![Snake board with rollout analytics](full_corpus_snake.png)

The held-out maximum was **+0.27493**. Its dead/live endpoints spanned only 0.00445 equity units. In the four independently seeded 1,296-trial batches the excess above the upper endpoint ranged from 0.26616 to 0.28439.

![Held-out massive backgame board with rollout analytics](heldout_massive_backgame.png)

| Quantity | Snake, training | Massive backgame, held out |
|---|---:|---:|
| White / Black pip counts | 215 / 33 | 191 / 55 |
| Current 1P Janowski cubeful | +0.24589 | +0.28812 |
| Learned life index on 1P inputs | 0.00000 | 0.61508 |
| Learned-life 1P cubeful | +0.30964 | +0.28807 |
| Board network 1P cubeful | +0.46030 | +0.42646 |
| Rollout cubeful | +0.73433 | +0.57957 |
| Current 1P Janowski vig | +0.16138 | +0.14373 |
| Learned-life 1P vig | +0.22513 | +0.14367 |
| Board network 1P vig | +0.37579 | +0.28207 |
| Rollout vig | +0.65255 | +0.43058 |
| Board network absolute vig error | 0.27676 | 0.14852 |

The frozen board network learns a correction to current 1P Janowski vig and can cross either Janowski endpoint. On the snake and massive backgame respectively it reduced absolute vig error by 43.7% and 48.2% relative to current 1P. The massive backgame was held out. Both cases were selected for their extreme rollout-to-envelope gaps.

The cards' Janowski endpoints use rollout probabilities. The current and fitted 1P results in the table use the native 1P probabilities. Both diagrams depict the state after White's checker play, with Black next to decide whether to double. [Diagram generator](plot_position_cards.py)

Importable positions with Jacoby and beavers enabled:

- Snake: `XGID=---------A-aBCBBCA--A--ei-:0:0:-1:00:0:0:3:0:10`
- Massive backgame: `XGID=a---CBB--------AA--ABAhBf-:0:0:-1:00:0:0:3:0:10`

## Using the results

For a compact candidate that retains Janowski's structure, the learned life index has the lowest measured vig RMSE and the strongest five-point match result. For the user's eventual assembled 1P equity, the board network had the best pooled result and the strongest performance on the fully batch-verified checker subset. Their relative ranking changes by position type. The next discriminating comparison would be checker and cube decision error with corrected cubeless race probabilities and a separately sampled set of ordinary games. The experiment measured equity accuracy; playing strength and production inference cost remain unmeasured.

The benchmark, fitted models, recomputable scores and inference entry point are linked in the [reproduction guide](README.md). [Training data](artifacts/cube_vig/train.jsonl.gz) · [Validation data](artifacts/cube_vig/validation.jsonl.gz) · [Held-out benchmark](artifacts/cube_vig/benchmark.jsonl.gz) · [Detailed scores](artifacts/cube_vig/scores.json) · [Per-row predictions](artifacts/cube_vig/test_predictions.jsonl.gz) · [Model choices](artifacts/cube_vig/fit.json)
