# S11 one-ply cube vig

This applies to the S11 models (and Stage 12). The production model, Stage 13 (`stage13`), values cubeful equity directly and uses no cube vig.

Cube vig is the cubeful value of a position minus its cubeless value, in units of the current cube. Select the estimator per S11 analyzer. The same setting is available on the batch APIs.

Choose `branch_net` (default), `ridge`, or `janowski`. Older models support only Janowski, which stays their default. The branch network is the five-epoch model selected by validation after S11 began bounding its cubeless probabilities. On the original 4,000-turn benchmark with Jacoby and beavers, vig RMSE was 0.02147 for the branch network, 0.02428 for ridge and 0.02951 for the Janowski parameters in use at the time. [Refreshed model comparison](experiments/cube_vig/BOUNDED_REFIT.md)

```python
from bgsage import BgBotAnalyzer

fitted = BgBotAnalyzer(eval_level="1ply")  # branch_net, the S11 default
janowski = BgBotAnalyzer(eval_level="1ply", cube_vig="janowski")
result = fitted.cube_action(board, cube_value=1, cube_owner="centered")
vig = result.optimal_equity - result.cubeless_equity
```

Both reference fits were trained with S11R2 (`stage11r`) in uncapped unlimited games with Jacoby and beavers. Other S11 weight sets can use the same parameters. Ridge applies to these reference rules. The branch network also supports other Jacoby/beaver combinations, match scores and finite maximum cubes. An explicit cube-life override selects the engine’s Janowski calculation. Standalone checker and cube searches use the selected estimator at their 1P leaves. The C constructor `bgsage_mobile_create_with_cube_vig` accepts the same three names. The original C constructor uses Janowski.

Rollouts choose the estimator once, using the configured opening checker and cube decision levels. A direct 1P decision for either purpose selects the analyzer’s normal estimator throughout the rollout. When both open deeper, the rollout uses Janowski for checker filtering, cube decisions, variance reduction and truncation, including any later switch to 1P. Consequently 1T uses the selected model, and 2T and 3T use Janowski. A nested truncated rollout counts as a deeper decision at the outer level. Truncation depth and ply do not select the estimator.

On six held-out cube actions spanning five settings, this policy changed mean 2T time from 439 to 125 ms and 3T time from 1,320 to 531 ms. 1T averaged 16.6 ms in both builds. Every 2T and 3T response matched explicit Janowski, including the reported probabilities and standard errors. Against the previous fitted policy, the largest change in optimal equity was 0.0353 at 2T and 0.0089 at 3T. All six positions kept their cube recommendations. [Paired policy benchmark](experiments/cube_vig/artifacts_match_fast/rollout_vig_policy.json)

For match play, the branch network reports its one-ply cubeless anchor on the same score-normalized scale as its cubeful equity. A rollout reports its cubeless equity and standard error in ordinary cubeless points. To compare that rollout's cubeless probabilities with its match cube decision, convert the probabilities with `cubeless_mwc` and then `mwc2eq` at the starting score and stake. The cube-vig benchmark uses separate fixed-stake cubeless rollouts at that score.

## Regular Janowski

The cube-life index `x` weights each continuation using `dead + x × (live − dead)`. The engine then compares the legal cube actions. Calculate `x` on the pre-roll board. Both players’ pip counts enter symmetrically, so reversing perspective preserves the index. [Implementation](cpp/src/cube.cpp)

**Unlimited play.** Use **0.758706102** for every contact position, including crashed positions. For a physical pure race, let `p = (roller_pips + opponent_pips) / 2` and interpolate linearly between adjacent columns below. Use the final value at and above 90 pips. The same parameters apply across Jacoby and beaver settings.

| Average remaining pips | 0 | 15 | 35 | 60 | 90+ |
|---|---:|---:|---:|---:|---:|
| Unlimited race cube life | 0 | 0.423252042 | 0.581221225 | 0.686341074 | 0.740386354 |

At 10 average pips the index is **0.2822**. At 25 it is **0.5022**, and at 75 it is **0.7134**. The biggest change from the previous rule is in short races, where the old 0.60 floor assigned substantial value to future doubles.

**Calibration.** We fitted the unlimited parameters to paired cubeful and fixed-stake cubeless rollouts, minimizing squared error in optimal cube vig. Each sampled turn retained its natural frequency, and the two unlimited settings received equal weight. On 4,000 held-out turns, vig RMSE fell from **0.02951 to 0.02648** with Jacoby and beavers on and from **0.02698 to 0.02540** with both off. Across the 698 physical races it fell from **0.01497 to 0.01275**. The game-clustered 95% interval for the race RMSE change was −0.00480 to +0.00045. [Fit, benchmarks and reproduction](experiments/cube_vig/JANOWSKI_LIFE.md)

**Match play.** Contact uses **0.68**, and pure races use `clamp(0.55 + 0.00125 × p, 0.60, 0.70)`. The match score still affects the dead and live endpoints through the match equity table. A candidate fitted across five settings improved average error, but increased held-out vig RMSE at 5-away/3-away from 0.03109 to 0.03458. The evidence supports separate calibration before changing the general match rule. The learned models retain their original Janowski reference values. [Five-setting comparison](experiments/cube_vig/JANOWSKI_LIFE.md#model-selection-and-the-five-rule-experiment)

### Comparison with branch_net

The table gives optimal cube-vig RMSE on the same 4,000 held-out turns at each setting using the public scalar S11R3 1P cube decision. Lower is better. Scores are in units of the starting cube, with match equities normalized at the starting score and stake. The last two columns count double/no-double choices that disagree with the pooled rollout on legal offers. [Benchmark and paired intervals](experiments/cube_vig/artifacts_janowski_life/branch_comparison.json)

| Rules (roller away first) | Regular Janowski | branch_net | Janowski offer disagreements | branch_net offer disagreements |
|---|---:|---:|---:|---:|
| Unlimited, Jacoby and beavers on | 0.02648 | 0.02143 | 24 / 2,583 | 25 / 2,583 |
| Unlimited, Jacoby and beavers off | 0.02540 | 0.02256 | 28 / 2,583 | 28 / 2,583 |
| 2-away / 4-away | 0.08253 | 0.03838 | 6 / 1,108 | 1 / 1,108 |
| 5-away / 3-away | 0.03109 | 0.02929 | 238 / 2,555 | 210 / 2,555 |
| 3-away / 7-away | 0.04684 | 0.03249 | 8 / 2,351 | 7 / 2,351 |

With both unlimited rules on, contact RMSE was **0.02855** for Janowski and **0.02304** for branch_net. In the 698 held-out races the corresponding scores were **0.01276** and **0.01106** under either setting. A further 1,600 independently sampled races confirmed the improvement from the historical Janowski rule (**0.01623**) to calibrated Janowski (**0.01303**), with a paired 95% interval for the reduction of 0.00084–0.00555. Branch_net scored **0.01213**. Its additional advantage of 0.00090 has a paired 95% interval of −0.00179 to +0.00339. Eleven of those fresh races had an exact next-roll outcome recognized by branch_net. Both estimators gave zero vig to rounding error on those positions. [Race confirmation](experiments/cube_vig/artifacts_janowski_life/confirmation.json) · [Model comparison](experiments/cube_vig/artifacts_janowski_life/branch_comparison.json)

On one warmed CPU core, branch_net took about **1.08–1.09×** the time of regular Janowski for a public scalar unlimited 1P cube action, and **1.18–1.31×** at the three match scores. These timings include Python call and result construction. [Timing protocol and results](experiments/cube_vig/artifacts_janowski_life/latency.json)

## How the fitted estimators price a pre-roll position

1. Compute the roller's S11 cubeless equity from board-valid probabilities. For either side, backgammon probability cannot exceed gammon probability, and gammon probability cannot exceed the chance of winning. Once a side bears off a checker, its gammon and backgammon loss probabilities are exactly zero. In a race, a side that has cleared the opponent's home board cannot lose a backgammon. S11 applies these rules to the evaluated board before scoring a checker play or pricing the cube.
2. Compute Janowski's dead and live values twice. The **no-double** branch keeps the current cube and its owner. The **accepted-double** branch has twice the stake and gives the opponent the cube. Each branch starts at its own Janowski interpolation, in units of that branch's stake.
3. Use the selected fit on each branch. Ridge uses a linear regression. The branch network uses a shared neural network. Add its output to the bounded interpolation, and apply the branch's payout and ownership bounds again. A centered Jacoby cube has values in [−1,+1]. A turned cube can exceed that interval. If the roller owns the cube, its value is bounded below by the cubeless anchor within the possible payouts. Opponent ownership gives the corresponding upper bound.
4. Double the accepted-double value to bring it back to original-cube units. For a legal offer, the opponent chooses the least valuable response for the roller among take, pass (+1), and a permitted beaver. The roller picks the better of offering and rolling. When the opponent owns the cube, the roller must roll.

There is an exact shortcut. If every legal move on every possible roll finishes with the same award, S11 knows both equities and their difference. For example, a guaranteed gammon at a turned cube has cubeless and cubeful equity +2 and vig 0. At a centered Jacoby cube the guaranteed gammon has cubeless equity +2, cubeful equity +1, and vig −1. The engine also settles an already completed game directly.

## Branch network

Each branch has 270 inputs. The first 26 describe the roller's cubeless probabilities, position and cube state, including the Janowski dead and live endpoints for that branch. The remaining 244 are the standard extended checker-board inputs from the roller's perspective. The model centers and scales each feature with its training statistics and clips the result to [−6, +6]. A 16-unit tanh hidden layer followed by a linear output predicts a correction in units of the branch's stake. Both branches use the same weights. The engine embeds the fitted weights and scaling values.

Pure races use the same neural network. Their Janowski starting point uses the pip-count cube-life rule, and the learned correction depends on the checker distribution, outcome probabilities and cube ownership. On 698 held-out physical races, vig RMSE was 0.01099 for the branch network and 0.01504 for Janowski. [Benchmark and parameters](experiments/cube_vig/BOUNDED_REFIT.md)

#### Other rules and match scores

Under the reference rules the engine uses the trained network directly. For other uncapped unlimited games, add the difference between the static Janowski estimates under the requested and reference rules to each network branch. The opponent's response uses the requested beaver rule. The fitted weights are shared across settings.

In matches, S11 estimates the 21-roll correction directly from the current position. A second network with 96 and 48 hidden units takes 72 inputs, including 36 tactical features reused from the board encoding. It starts from a Janowski estimate of the opponent’s next cube opportunity and corrects each live branch in that branch’s own stake units. The engine applies payout and ownership bounds and converts the accepted double through the match equity table to compare it with no double and pass. Dead branches settle at their fixed-stake cubeless value. Pure races use the same procedure with their race probabilities, checker features and pip-dependent Janowski cube life.

On the same 4,000 held-out boards, this model scored 0.02147 vig RMSE with both unlimited rules on, 0.02261 with both off, 0.03826 at 2-away/4-away, 0.02929 at 5-away/3-away, and 0.03246 at 3-away/7-away. The first away count belongs to the roller. The exhaustive 21-roll model supplied training targets and is available in engine revision `b640d97`. [Match model, scores and timings](experiments/cube_vig/MATCH_FAST.md) · [Rollout protocol](experiments/cube_vig/RULE_TRANSFER.md)

The native S11 option reproduced all 4,000 held-out double, take and beaver decisions from the frozen research model. The largest difference in optimal pre-roll equity was 0.00000016. The same replay checked flipped post-move positions and compared scalar and batch scores for 69,520 legal checker moves. [Public API parity](experiments/cube_vig/artifacts/cube_vig_population_bounded_refresh/native_branch/public_parity.json) · [Replay script](experiments/cube_vig/verify_native_branch.py)

#### Evaluation speed

The second optimization pass (December 8, 2026) compares the public S11R2 analyzer with revision `81b90fd`. Each number below is the time for one complete pre-roll cube action. The first away count belongs to the roller.

| Rules | 1P before → after (µs) | 2P before → after (ms) | 3P before → after (ms) |
| --- | ---: | ---: | ---: |
| Unlimited, Jacoby and beavers on | 21.33 → 11.96 | 0.665 → 0.616 | 10.21 → 9.44 |
| Unlimited, both off | 21.45 → 12.03 | 0.696 → 0.630 | 11.35 → 10.00 |
| 2-away / 4-away | 22.90 → 13.37 | 0.910 → 0.815 | 15.62 → 13.99 |
| 5-away / 3-away | 24.40 → 14.44 | 1.247 → 1.091 | 20.41 → 17.54 |
| 3-away / 7-away | 24.95 → 14.99 | 1.237 → 1.072 | 20.22 → 17.69 |

The public scalar analyzer passes its loaded strategy directly into native code and constructs the result once. This also speeds up Janowski. Within `branch_net`, the native evaluator groups the board features for the first neural layer, shares board geometry across cube branches and reuses score-specific match equity table entries. At a dead cube, checker search can settle the fixed stake directly. Rollout variance reduction can reuse an endpoint's canonical evaluation across rolls while preserving each roll's original checker ranking and the played move's probabilities.

The two versions ran on the same pinned Windows CPU, alternating blocks of identical positions. Each setting used 4,000 held-out turns at 1P, 384 at 2P and 32 at 3P. Repeating the public comparison with each distinct board assigned to only one setting gave a 1.64–1.75× 1P speedup. An independent native-only timing on 15,239 fresh, deduplicated boards drawn from all three splits gave a 1.11–1.18× speedup. In the full public comparison, 2P with a cap of 4 improved by 1.11–1.24×, and 1P checker analysis by 1.03–1.08×. [Paired times, inputs and protocols](experiments/cube_vig/artifacts_match_fast/runtime_optimization_pass2.json)

All five held-out benchmark vig RMSEs changed by less than 0.000000002, including the pure-race subsets. The frozen scalar and batch forecast replay passed on all 20,000 cases. All 65,832 supplemental cube actions matched, including capped and post-Crawford cases, with a maximum change in optimal equity of 0.00000203. Every candidate kept its rank in 5,085 checker plays covering 90,010 legal moves. [Accuracy results](experiments/cube_vig/artifacts_match_fast/runtime_optimization_pass2.json)

Seeded 36-trial cube rollouts on six fixtures took 0.070 → 0.028 seconds at one half-move, 2.76 → 1.99 seconds at four half-moves, and 24.72 → 21.69 seconds for full games. These are medians over three single-worker runs of all six fixtures. Full-game recording took 20.95 → 20.06 seconds, within the observed timing variation. All 18 rollout cube decisions, equities and probabilities matched, as did all 5,452 checker plays in 216 separately recorded games. [Seeds, fixtures and raw replicate times](experiments/cube_vig/artifacts_match_fast/runtime_optimization_pass2.json)

In a direct comparison on the same optimized build, those 1P-policy rollouts took 8.29 ms with Janowski and 26.89 ms with `branch_net` at one half-move, 0.471 and 1.849 seconds at four half-moves, and 3.432 and 13.618 seconds for full games. Recording took 4.057 and 16.271 seconds. Both models started from the same fixtures and seed. Each used its own decisions during play, which can change the subsequent positions. [Same-build rollout samples](experiments/cube_vig/artifacts_match_fast/runtime_optimization_pass2.json)

Against Janowski in the previous `81b90fd` build, the optimized `branch_net` took 2.29× as long at one half-move, 3.80× at four half-moves, 3.63× for full cube rollouts (3.49 → 12.67 seconds), and 3.56× for full-game recording. [Previous-build Janowski rollout samples](experiments/cube_vig/artifacts_match_fast/runtime_optimization_pass2.json)

Before the rollout policy above took effect, for public cube actions using the named S11R2 rollout levels, six seeded held-out boards (three contact, three pure races) were each timed under all five rule settings with eight workers. The paired means on the optimized build were 13.01 ms for Janowski and 15.84 ms for `branch_net` at 1T (1.22×), 117.47 and 399.73 ms at 2T (3.40×), and 590.72 and 1,501.10 ms at 3T (2.54×). A comparison against Janowski at `81b90fd` yielded 1.22×, 3.36× and 2.34×, respectively. The standard presets ran all 72 trials to five half-moves for 1T and all 360 trials to seven half-moves for 2T and 3T. The short 1T calls used elevated process priority to reduce scheduling variation. [Panel, rules and paired measurements](experiments/cube_vig/artifacts_match_fast/runtime_optimization_pass2.json)

##### Earlier comparison against `515a794`

Revision `81b90fd` used the same trained parameters as `515a794`. It tabulated the first-layer contribution of each checker count on each point, reused tactical board inputs across perspectives and cube branches, and evaluated the small neural layers with vector arithmetic. Search reused checker evaluations when two rolls reached the same board and rechecked near-ties before choosing a move.

The following desktop measurements compare complete S11R2 calls on the same turns. The first away count belongs to the roller. A ratio of 1.00× means the optimized branch network and Janowski took equal time.

| Rules | 1P cube action, optimized / Janowski | 2P cube action, previous → optimized | 2P speedup | 2P optimized / Janowski |
| --- | ---: | ---: | ---: | ---: |
| Unlimited, Jacoby and beavers on | 1.05× | 1.53 → 0.70 ms | 2.18× | 1.34× |
| Unlimited, both off | 1.06× | 1.63 → 0.74 ms | 2.22× | 1.40× |
| 2-away / 4-away | 1.11× | 2.07 → 0.96 ms | 2.16× | 1.74× |
| 5-away / 3-away | 1.17× | 2.98 → 1.28 ms | 2.32× | 2.24× |
| 3-away / 7-away | 1.19× | 2.66 → 1.29 ms | 2.07× | 2.24× |

The benchmark interleaved the previous and optimized Release builds on one pinned Windows CPU core, each with its matching Python analyzer. Each setting used 4,000 held-out turns for 1P cube actions and 384 for 2P, with four repetitions and cold search caches. The table averages each position’s median time. Other jobs were running on the workstation, so the paired ratios are more portable than the absolute times. The same comparison found 2.01–2.10× faster 1P checker analysis and 2.26–2.49× faster 3P cube actions (32 turns per setting for 3P). A maximum cube of 4 gave 1.96–2.22× faster 2P cube actions. [Timing and accuracy results](experiments/cube_vig/artifacts_match_fast/runtime_optimization.json)

On the five uncapped rollout benchmarks, the largest change in vig RMSE was under 0.000000002. All 20,000 held-out cube decisions matched the frozen forecasts. A separate comparison against the previous engine found identical actions on 57,505 capped 1P cases and 3,815 capped or uncapped 2P cases. At 2P all five reported checker probabilities matched on every case, and the largest absolute change in no-double or effective double/take equity was below 0.0000015.

#### Maximum cube

Pass `max_cube_value` on the analysis call. Zero selects uncapped play. Positive limits are powers of two starting at 2, and must be at least the current cube. The standalone C API accepts the cap through `bgsage_mobile_analyze_with_cube_limit`.

For a live capped branch, start with the ordinary learned `branch_net` value for its board, owner, stake and score. Add the change in Janowski's estimate when future redoubles end at the specified cap, then enforce payout and ownership bounds. The last permitted double gives the taker a fixed stake. The correction uses the existing weights and carries the cap through search and rollouts.

For example, with the cube at 2 and a cap of 4, an accepted double freezes the cube at 4 and a beaver is unavailable. With a cap of 8, an ordinary take gives the receiver a 4-cube with one potential redouble. A beaver instead gives them a frozen 8-cube. Each response is priced at its own stake. At the cap, both 1P cubeful and cubeless equity equal the fixed-stake value, giving zero vig. In a match this settlement uses the match equity table. The published rollout RMSEs above are for uncapped play.

```python
result = fitted.cube_action(board, cube_value=2, cube_owner="player", max_cube_value=4)
```

## Ridge parameters and positional variation

For each feature, subtract its training mean and divide by its training scale. The branch correction in equity units is

```text
z[i] = clamp((f[i] - mean[i]) / scale[i], -6, +6)
correction = -0.00948940404 + sum(weight[i] * z[i])
```

There are **26 fitted slopes and one intercept**, shared across cube owners, game plans, and races. For normalization each scale is the training standard deviation floored at 0.025. The means and scales came from the training positions and their legal take branches. The ridge regression used an L2 penalty of **64**. No-double examples had weight 1 and legal take examples weight 0.5. The targets used separate cubeful and cubeless full-game rollouts. This objective estimates the vig to add to S11's cubeless evaluation. [Full-precision weights, means and scales](cpp/include/bgbot/cube_vig_ridge.h) · [Training implementation](experiments/cube_vig/population_models.py)

| Inputs, in coefficient order | Standardized slopes, rounded |
|---|---|
| Win probability, win × loss probability, total gammon probability, win gammon minus loss gammon, total backgammon probability | +0.003301, +0.000408, +0.001323, −0.006417, +0.000580 |
| Pure-race indicator, roller pips, opponent pips, opponent minus roller pips | −0.000092, −0.000660, −0.001859, −0.001422 |
| Roller on bar, opponent on bar, roller borne off, opponent borne off | −0.002523, −0.000405, −0.004584, +0.004943 |
| Roller and opponent hitting-shot counts divided by 36, then each side's rearmost checker position divided by 24 | +0.002141, −0.001720, −0.004974, +0.006153 |
| Centered cube, roller owns cube, centered Jacoby active | −0.002471, −0.007991, −0.002471 |
| S11 cubeless equity, branch dead value, live value, live minus dead, starting cube life, interpolated Janowski value | −0.000056, −0.001560, +0.003099, +0.019593, +0.000257, +0.001690 |

The largest individual coefficient is on **live minus dead**. One training standard deviation of that gap (0.18492) changes the correction by +0.01959 equity units with the other inputs fixed, before clipping. Many inputs move together. For example, doubling changes ownership, centered Jacoby status, the branch endpoints and their spread simultaneously.

On one centered contact position, Janowski prices no double at +0.55487 and double/take at +0.56242, so it offers. Ridge prices the same branches at +0.59484 and +0.57187, so it plays on. Both evaluations use the same cubeless probabilities. [Board and regression test](tests/test_s11_cube_vig.py)

## Pure races and checker moves

In contact the frozen starting cube life for ridge is 0.68. In a physical pure race it is `clamp(0.55 + 0.00125 × average of both pip counts, 0.60, 0.70)`. Ridge keeps that starting interpolation and applies the same 26 coefficients. The race indicator is one and the two hit inputs are zero. Pip counts, checkers borne off, rearmost checkers, outcome probabilities, ownership and branch endpoints still vary. A position that can be settled exactly takes the shortcut above. In the 59 pure races in the original confirmation run, vig RMSE was **0.00801** with ridge and **0.01205** with Janowski. The race-only 95% interval for improvement includes zero.

For a completed checker move, compute vig canonically for the next roller, reverse the sign and add it to the original mover's **parent-selected cubeless evaluation**. Respect the mover's payout and ownership bounds on the result. This preserves S11's checker-network selection while giving both sides the same interpretation of the next cube opportunity. Flipping perspective swaps the relative cube owner and preserves the stake.

The published fits and scores below used the engine version before S11 applied these bounds at the neural-network output. Across all 384 fresh confirmation turns, vig RMSE was **0.02343** for ridge and **0.02788** for Janowski with the same exact-settlement rule (16.0% lower). The paired 95% interval for the reduction was 0.00102–0.00759. This is a rollout-equity benchmark. [Benchmark design and full results](experiments/cube_vig/PREROLL_MODELS.md)
