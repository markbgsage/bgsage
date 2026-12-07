# Modeling the cube vig on played unlimited positions

The [10,000-turn training study](LARGE_POPULATION.md) repeated this comparison on 6,400 fresh games. It selected the branch neural network and reports results on a separate 4,000-turn benchmark. The smaller study below documents the ridge option shipped in S11.

**For ordinary unlimited play, use the compact direct branch regression with exact settlement of certain outcomes.** Train on naturally reached pre-roll positions. It corrects the Janowski no-double and accepted-double continuations and resolves the legal decision. It improved on production in all three held-out samples after applying the same exact rule to each estimator. On the final 384 turns from new games, vig RMSE fell from **0.02788 to 0.02343** (16.0%). The paired 95% interval for the absolute reduction was **0.00102–0.00759**. The direct regression also beat the calibrated historical life model on that panel by 0.00384 (paired 95% interval 0.00055–0.00730). The CLI defaults to this regression and exact settlement. [Direct model](artifacts/cube_vig_population_preroll/selection/direct_branch.pkl) · [Confirmation results with exact settlement](artifacts/cube_vig_population_confirmation/exact_scores.json)

All entries below are per-turn vig RMSE in units of the current cube. The main and first fresh columns use the same joint exact-settlement rule as the final column. The unmodified confirmation column preserves the original frozen experiment, in which every model subtracts the raw production cubeless value, even on positions with a provably exact award.

| Model | Main benchmark, 320 | First fresh, 96 | Confirmation, 384, unmodified | Confirmation, 384, exact settlement |
|---|---:|---:|---:|---:|
| Production Janowski | 0.03486 | 0.03576 | **0.02788** | 0.02788 |
| Production with board/payout bounds | 0.03486 | 0.03577 | 0.03786 | 0.02789 |
| Constant life per network, native race rule | 0.02944 | 0.03679 | 0.03572 | 0.02492 |
| Smooth position-dependent life | 0.02816 | 0.03552 | 0.03569 | 0.02487 |
| State-dependent jump volatility | 0.03120 | 0.03788 | 0.03742 | 0.02730 |
| Direct branch regression | 0.02728 | **0.03389** | 0.03552 | **0.02343** |
| Direct optimal-vig neural network | 0.03034 | 0.03671 | 0.04025 | 0.03022 |
| Archive-trained life, population-calibrated | **0.02704** | 0.03749 | 0.03740 | 0.02727 |
| Archive-trained board network, population-calibrated | 0.02915 | 0.03572 | 0.03762 | 0.02736 |

On confirmation, direct regression reduced mean absolute vig error from 0.01878 to 0.01534. For the user's additive objective, adding this vig to the **original** production cubeless equity reduced cubeful RMSE from 0.05353 to 0.05026. Using exact cubeless equity as well on the eight certified turns gave cubeful RMSE **0.04325** versus **0.04702** for production with the same exact rule. For 325 contact positions the vig RMSE comparison was 0.02524 versus 0.02987, and for 59 physical races it was 0.00801 versus 0.01205. The race improvement's paired interval includes zero. [Unmodified confirmation scores](artifacts/cube_vig_population_confirmation/scores.json) · [Confirmation dataset](artifacts/cube_vig_population_confirmation/benchmark.jsonl.gz)

One confirmation position explains the sharp difference between the two confirmation columns. In game 69, turn 42, the roller with an opponent-owned 2-cube wins a gammon on every roll. Cubeless and cubeful equity both equal +2 and vig equals 0. The raw 1P cubeless value was +2.50040. Production's cubeful and cubeless errors canceled in its original vig. A model that returned the correct cubeful value then appeared to predict −0.50040 of vig. The exact rule identified this from the board before confirmation scores were read. In all eight certified positions both exact equities matched the independent rollout labels. [Exact positions and raw predictions](artifacts/cube_vig_population_confirmation/settlement_and_errors.json)

## What the held-out games show

The 640 training turns came from the fixed draw used in the earlier checker study. A December 7 follow-up measured how the ridge fit varied with training size. Across 100 nested random subsamples of the training turns, mean vig RMSE on the same 192 validation turns was 0.03269 at 80, 0.03131 at 160, 0.03037 at 320 and 0.02971 at all 640. Each fit used the original penalty of 64, its own training normalization and the same exact-settlement rule. Janowski scored 0.03684. The last doubling still improved the fit. The study did not measure accuracy above 640 training turns. [Learning-curve measurements](artifacts/cube_vig_population_preroll/models/ridge_validation_learning_curve.json)

On the primary benchmark the validation-selected cube-life model reduced vig RMSE by **22.1%**, from **0.03486 to 0.02714**. The 95% game-bootstrap interval for the absolute reduction was 0.00527 to 0.01016. Assembled cubeful RMSE fell from 0.05791 to 0.05251. The compact direct regression scored 0.02748 on vig and 0.05284 on cubeful equity. The paired 95% interval for its vig RMSE minus the life model's was −0.00146 to +0.00212. These 320 turns distinguish both candidates from current Janowski but do not resolve the small difference between them. [Primary held-out scores](artifacts/cube_vig_population_preroll/selection/test_scores.json)

Both contact and centered Jacoby contribute materially to the improvement. On 275 contact turns the life model scored 0.02879 versus production's 0.03694. On 138 centered turns the figures were 0.03449 and 0.04432. On 45 pure races they were 0.01314 and 0.01738, with a game-bootstrap interval for improvement of −0.00304 to +0.00992. On the 228 occurrences absent from every split of the old archive the scores were 0.02576 and 0.03392. A secondary equal-game weighting gave 0.02875 and 0.03655.

Cube ownership helps explain the signed vig. In the training data the mean was +0.0814 when the roller owned the cube and −0.0675 when the opponent owned it. With a centered Jacoby cube the mean was −0.0070, but mean absolute vig was 0.1093. Jacoby can eliminate gammon gains or losses while the cube is centered, and those effects can offset in an overall signed mean. The mean absolute vig on the primary test was 0.0934. [Training distribution and formula checks](artifacts/cube_vig_population_preroll/selection/verification.json)

The first fresh 96 turns gave a different ranking. The calibrated life model scored 0.03749 against production's 0.03576. The direct regression scored 0.03397. On game 95, turn 24, the cube was centered. The genuine cubeless rollout gave −0.92467 while the no-double rollout gave −0.73940, for a vig of **+0.18526** (SE 0.00964). The calibrated life fit predicted **−0.10181**. Its two independent half-rollout estimates were +0.17912 and +0.19141. Everyone correctly chose no double. Under Jacoby, suppressing net gammon losses at a dead cube was worth +0.38599 to the roller. Future cube action cost about 0.20073 of that benefit. The fitted model charged too much for future cube action, and the production cubeless base also missed by +0.08466. This one position supplied 61% of the model's squared vig error on that panel. [Fresh scores](artifacts/cube_vig_population_replication/scores.json) · [Position-level diagnosis](artifacts/cube_vig_population_replication/settlement_and_errors.json)

The primary reference uses 1,152 paths per cubeful and cubeless policy per test state. Median estimated vig SE was 0.00514. Only three of 320 root decisions differed between independent halves, and scoring root actions selected with one half and priced with the other gave 0.02728 for the life model. On the 103 selected turns with older 3P cubeful rollouts, combining the older cubeful estimate with the new genuine cubeless reference gave vig RMSE 0.03536 for the life model and 0.04047 for production. These diagnostic rows contain more races than the full benchmark and use a different evaluator and policy. [Precision audit](artifacts/cube_vig_population_preroll/labels/reference_quality.json) · [Matched reference comparison](artifacts/cube_vig_population_preroll/depth_reference_qa.json)

The Janowski dead/live interval also describes a model family rather than a universal bound on rollout equity. We used the cubeless **rollout** probabilities and allowed one common life index anywhere in [0,1]. We considered every change in optimal action within that interval, including take, pass and beaver responses. On the 320 primary test turns, 24 pooled estimates lay more than 0.005 outside the attainable optimal-equity range and six lay more than 0.020 outside. The largest gap was 0.09395 on game 413, turn 15. Its cubeful estimate was −0.22953 versus an attainable range of −0.13558 to −0.11104. The estimated vig SE was 0.00645. These comparisons also contain finite-rollout and 2P policy error. [Envelope calculation](population_verify.py) · [Measured gaps](artifacts/cube_vig_population_preroll/selection/verification.json)

## Question and scoring rule

How much equity does access to the doubling cube add to the roller’s cubeless equity on a turn actually reached in ordinary unlimited play? The benchmark uses the roller before any offer or roll. The same nonterminal state after the previous checker play has the opposite signed value for the previous mover. A board with known dice and a checker play still to choose is a different decision. Settlement ends the sequence. An opening contest has restricted dice and no legal offer.

Each realized eligible turn has equal sampling probability within its split. A long game therefore contributes more turns. The primary frame uses standard-start games played by historical Sage 3P with legal opening rolls. The independent replication uses fresh games played by current Sage 2P. All splits keep whole games together. The rules for selection, ownership and the opening are in the [data protocol](PREROLL_DATA.md).

The first fresh sample contained 96 turns. Its ranking differed from validation. Before generating any further games we specified a final confirmation of 384 uniformly drawn turns from 512 independently seeded, current-policy games, with game master seed 1794292371 and label master seed 428723151. Each state receives four paired 144-trial batches. The original validation choice and all competing fitted models stay frozen. The prespecified comparisons on the final panel are calibrated archive life versus production, direct branch regression versus production, and those two estimators against each other. We report each panel separately because the first fresh sample motivated the confirmation.

The reference vig is optimal root cubeful rollout equity minus a **separate cubeless rollout** on the same position, both in current-cube units. Pure cubeless play counts full gammon and backgammon payoffs even when Jacoby applies to the cubeful game. The cubeless chances from a cubeful trial can reflect cube-aware checker choices and can be estimated before bearoff following a pass. The independent cubeless game uses cubeless checker play throughout. The two runs share dice within each independently seeded batch. “Optimal” describes the root comparison given the reference branch estimates. Subsequent checker and cube choices use the specified 2P policy. [Reference generator](preroll_labels.py)

The reference pools no-double and forced-take results before resolving the root. A pass pays +1 to the roller. After a take, both players continue at twice the stake. When allowed, the responder chooses the least favorable of take, beaver and pass for the doubler. The roller then chooses the better of rolling and offering. An opponent-owned cube makes rolling compulsory. All reference labels retain their Monte Carlo variation. A separate cross-fit chooses the action using half the independent batches and prices it on the other half.

The primary loss is the squared error of **predicted vig against reference vig**, averaged equally over sampled occurrences. Each model reports its vig as predicted cubeful equity minus the same production 1P cubeless estimate. The training target for an absolute-equity head is therefore the production cubeless estimate plus reference vig. We separately measure error against absolute rollout cubeful equity. Changing the base cubeless estimate would change the second measurement even if the vig model stayed the same.

## Candidates and model selection

The primary control is the corrected production Janowski model with its legal immediate cube decision. A second control imposes the same probability and equity bounds as the learned methods. Physical bounds exclude impossible gammons and backgammons. Centered Jacoby limits the optimal value to [−1,+1]. A turned cube can yield a value outside that interval. Owned-cube sign constraints against the estimated cubeless base are model assumptions; the true sign guarantee is relative to optimally played cubeless equity. [Bounds](BOUNDS.md)

| Candidate | Training and inference |
|---|---|
| Contact or network-specific life | Fit a contact cube-life index, optionally with deviations shrunk toward the shared index. Keep the production pip-count rule in pure races. |
| Position-dependent life | Fit a smooth bounded index from the five cubeless outcome probabilities and board features. Compute the no-double and take branches with that index. |
| Jump model | Use the linear jump-diffusion continuation formula. Fit a constant jump volatility or a bounded state-dependent volatility, then resolve the legal root decision. |
| Direct branch residual | Use ridge regression or a small neural network to correct Janowski’s no-double and take values. The branch labels supplement the loss on optimal vig. |
| Direct optimal-vig network | Train a separate 16-hidden-unit network with one scalar output on optimal vig alone. It corrects the bounded baseline and receives native board features, probabilities and cube context. |
| Historical transfer, life and board network | Apply each frozen historical model separately to no-double and accepted-double states. Train one blend coefficient per model on the representative training positions before resolving the root. This tests whether the larger challenge archive supplies useful information after population calibration. |

Tune on the training and validation games. Select the candidate or control with the lowest validation vig RMSE; record a model package and hashes of its frozen predictions before scoring test labels. Quote game-cluster paired intervals for differences on the primary benchmark. Population inference keeps the stored model coefficients fixed when the checker path supplies parent-selected probabilities. The independent replication also uses the model frozen by this procedure. [Population fits](population_models.py) · [Single-output fit](population_optimal_net.py) · [Archive transfer](population_transfer.py) · [Selection and scoring](population_compare.py)

The jump implementation uses the paper's linear approximation with one effective volatility shared by the local and remote jumps. Centered Jacoby play uses the single-game end values. The comparison tests that implementation and its fitted volatility functions. [Higgins, *Cube Handling in Backgammon Money Games Under a Jump Model*](https://arxiv.org/abs/1203.5692) · [Formula](jump_model.py)

The network-constant alternative kept the production pure-race rule, `clip(0.55 + 0.00125 × average pips, 0.6, 0.7)`. Production uses 0.68 in contact. Validation favored weakly shrinking each contact network's fitted index toward a pooled value. The contact average was 0.778 across 530 training turns. Examples were 0.808 for `att_anch` (86 turns), 0.775 for `att_att` (57), and 0.745 for `att_prim` (51). The direct model selected on validation was a ridge regression with penalty 64 on compact board, probability and cube features. The two direct branch neural-network alternatives scored 0.03513 and 0.03953 validation vig RMSE compared with the ridge's 0.02985. [Fitted parameters, training counts and validation results](artifacts/cube_vig_population_preroll/models/fit.json)

## Using the fitted model

S11 exposes the direct branch ridge and exact-settlement rule through `BgBotAnalyzer(cube_vig="ridge")`. The S11 default is `"branch_net"`. The compiled implementation uses the frozen coefficients documented below. [Engine usage and parameters](../../CUBE_VIG.md) · [Public API reproduction against the frozen forecasts](verify_native_s11.py)

An optional analytical rule enumerates all 21 unordered dice rolls and every legal checker play when the roller can bear off all remaining checkers this turn. If every continuation finishes with the same award, the cubeless payoff and the optimal cubeful payoff are known exactly, including Jacoby and the ability to cash. The evaluator returns their difference directly. There were four such positions on the 320-turn benchmark, three on the first fresh panel and eight in the 384-turn confirmation. The rule was developed after the initial fits and the 96-turn analysis. Its confirmation overrides were recorded from board geometry before scoring the confirmation labels. It can be applied identically to every candidate and to production. The original frozen comparisons all use the unmodified production cubeless base. [Exact rule](population_exact.py) · [Frozen confirmation overrides](artifacts/cube_vig_population_confirmation/exact_forecasts.json)

The validation-selected fit blends the historical gradient-boosted cube-life model at 89% with bounded production Janowski at 11% for each continuation. It evaluates the no-double and accepted-double states separately. For a take it transfers ownership to the opponent, doubles the stake and turns off centered Jacoby. Either player’s legal cube decision is then priced in the original stake. The blend was fitted on the 640 population training turns. [Frozen selection](artifacts/cube_vig_population_preroll/selection/selection.json) · [Model package](artifacts/cube_vig_population_preroll/selection/winner.pkl)

On the 320 held-out boards the no-double life index has mean 0.727, median 0.761 and 10th–90th percentiles of 0.623–0.834. Its mean is 0.750 in contact (275 turns) and 0.587 in physical races (45 turns). On the 228 turns when an offer is legal, the hypothetical take index has mean 0.723, median 0.725 and 10th–90th percentiles of 0.665–0.823. These are calibrated model outputs before applying payout bounds. When the dead and live values coincide, the index has no effect on equity. [Histogram](artifacts/cube_vig_population_preroll/selection/cube_life_distribution.png) · [Distribution statistics](artifacts/cube_vig_population_preroll/selection/cube_life_distribution.json)

From the engine checkout, pass JSONL with the 26-entry Sage board, `perspective` (`pre_roll` or `post_move`), `owner` (`centered`, `player`, or `opponent`, relative to the supplied player) and `cube_value`. Output includes `cubeless`, `vig` and their sum `cubeful`, signed for that player in units of the supplied stake. The default post-move path flips to the canonical roller. To reproduce the actual checker-play probability inputs, also supply the original mover's `parent_board` and pass `--checker-parent`. The package uses ordinary uncapped unlimited rules with Jacoby and beavers. A completed game settles exactly.

For adding canonical vig to an existing checker evaluation, use `--add-to-checker-base --settle-certain` with the parent supplied. This computes the vig in roller orientation, changes its sign for the mover, adds it to the native checker's original parent-selected cubeless equity, and applies the board's equity limits. On 320 main test positions the direct regression scored **0.02728 on vig and 0.05256 on cubeful equity**, versus **0.03488 and 0.05817** for the analytically settled native checker. The validation-selected archive life fit scored 0.02704 and 0.05188. No further projection changed either additive result by more than 0.000001. Both canonical orientations were also compared directly on 89 nonterminal pairs, including turns with a different network in the parent. The largest canonical sign discrepancy was zero. [Checker-path comparison](artifacts/cube_vig_population_preroll/checker_view/checker_base_scores.json)

Without exact settlement, one guaranteed gammon makes the additive checker-path vig RMSE rise to 0.05177. On game 38, turn 46, from the previous mover's perspective the parent network predicted cubeless −2.78977, the canonical route predicted −2.03986, and both true equities were exactly −2. Enforcing the payout bound while retaining the erroneous parent cubeless estimate reports a fictitious +0.78977 vig. Settling both equities gives the correct vig of zero. Native checker results matched the public checker entry point on all 320 cases. [Exact-turn audit](artifacts/cube_vig_population_preroll/settlement_and_errors.json)

```powershell
$env:BGSAGE_BUILD_DIR = (Resolve-Path 'build').Path
python experiments/cube_vig/population_inference.py positions.jsonl
python experiments/cube_vig/population_inference.py positions.jsonl --settle-certain
python experiments/cube_vig/population_inference.py checker_positions.jsonl --add-to-checker-base --settle-certain
python experiments/cube_vig/population_inference.py positions.jsonl --model logs/cube_vig_population_preroll/selection/winner.pkl --no-settle-certain
```

For strict historical replay on this Windows checkout, set `BGSAGE_BUILD_DIR` to `logs/cube_vig_population_preroll/native` and pass `--strict-replay`. This selects the original Python 3.14 extension whose hash is recorded in the fitted model.

For a refit, first generate both draws and their rollout labels per the [data protocol](PREROLL_DATA.md). The two transfer controls also require the historical fit reproduced in the [archive instructions](README.md). Then run the following from the engine checkout with the corrected native build selected.

```text
python experiments/cube_vig/population_models.py features
python experiments/cube_vig/population_checker_inputs.py
python experiments/cube_vig/population_models.py fit
python experiments/cube_vig/population_optimal_net.py
python experiments/cube_vig/population_transfer.py
python experiments/cube_vig/population_compare.py lock
python experiments/cube_vig/population_compare.py export-direct
python experiments/cube_vig/population_replication_score.py freeze
python experiments/cube_vig/population_models.py score
python experiments/cube_vig/population_compare.py score
python experiments/cube_vig/population_replication_score.py score
python experiments/cube_vig/population_replication_score.py freeze --fresh logs/cube_vig_population_confirmation
python experiments/cube_vig/population_replication_score.py score --fresh logs/cube_vig_population_confirmation
python experiments/cube_vig/population_verify.py
python experiments/cube_vig/preroll_life_distribution.py
```

For each of the three run directories, run `population_exact_score.py freeze --panel <run-directory>` before `population_exact_score.py score --panel <run-directory>` to reproduce the supplementary exact-settlement comparison.
