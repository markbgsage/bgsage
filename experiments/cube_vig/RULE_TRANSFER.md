# Transferring the S11 cube-vig model between rule sets

## Results

The 21-roll correction improved cube-vig RMSE at all three match scores. The largest reduction was 58.1% at 2-away/4-away. Both corrections reproduce the published model exactly under the reference rules. With Jacoby and beavers both off, the difference was smaller than the uncertainty of the comparison.

| Rules, roller away first | Static Janowski alone | Static transfer | 21-roll transfer | Static minus 21-roll, paired 95% interval |
|---|---:|---:|---:|---:|
| Unlimited, Jacoby and beavers on | 0.02951 | 0.02147 | 0.02147 | 0 by construction |
| Unlimited, Jacoby and beavers off | 0.02701 | 0.02261 | 0.02232 | +0.00030 [−0.00013, +0.00076] |
| 2-away/4-away | 0.08247 | 0.08044 | 0.03371 | +0.04673 [+0.04380, +0.04968] |
| 5-away/3-away | 0.03107 | 0.03019 | 0.02926 | +0.00093 [+0.00014, +0.00168] |
| 3-away/7-away | 0.04681 | 0.04226 | 0.03037 | +0.01188 [+0.00949, +0.01431] |

At 2-away/4-away, the 4-away opponent already loses the match on a single at a 2-cube. Redoubling to 4 can turn their own single win into a match win. The 21-roll calculation prices that opportunity on their next turn. Across the 1,212 positions with the 4-away opponent holding the 2-cube, static and 21-roll transfer scored 0.12826 and 0.03257. Across the 1,243 positions where the 2-away roller held the 2-cube, vig was exactly zero. Plain 21-roll Janowski also scored well at this score, 0.03276 overall. The transferred network had the lowest RMSE of the four estimators at 5-away/3-away and 3-away/7-away.

| Rules | Positions with a live cube | Live-only RMSE, static / 21-roll | Legal root offers | Offer disagreements, static / 21-roll |
|---|---:|---:|---:|---:|
| Unlimited, both on | 4,000 | 0.02147 / 0.02147 | 2,583 | 25 / 25 |
| Unlimited, both off | 4,000 | 0.02261 / 0.02232 | 2,583 | 28 / 33 |
| 2-away/4-away | 2,320 | 0.10562 / 0.04426 | 1,108 | 4 / 1 |
| 5-away/3-away | 3,767 | 0.03110 / 0.03015 | 2,555 | 219 / 207 |
| 3-away/7-away | 3,740 | 0.04370 / 0.03141 | 2,351 | 8 / 8 |

The opposite-away asymmetry matters even when the roller has no legal cube decision today. A position can have substantial vig because the other player owns a valuable future redouble. Offer disagreements measure only the roller's current double/no-double choice against the pooled reference. Separate half-rollout estimates preserved the direction of each full-panel RMSE comparison.

Parallelizor completed 62,512 new paired batches, covering 3,907 distinct states per alternate rule and 576 trials per policy per state. All 384 workers succeeded in 4 minutes 18 seconds from submission through final worker exit. Estimated EC2 Spot cost was $7.57 across all 334 observed hosts, including spare capacity. All hosts terminated. The reference-rule row uses the previously verified same-seed rollouts.

The cube-vig labels use separate, genuinely cubeless checker play. At match scores, the research engine freezes the stake and retains the score when choosing moves, evaluating dice luck and settling the game. The cubeful references follow the published rollout convention in which the no-double branch drives checker play while both no-double and take continuations are active. On a separate 96-position legal-offer audit using one 144-trial replicate, pricing the two branches with independent checker trajectories gave static / 21-roll RMSE of 0.04999 / 0.03902, compared with 0.05179 / 0.04153 under the shared policy. The estimates measure S11 rollout play at the specified scores. [All scores](artifacts_rule_transfer/scores.json) · [Independent-branch audit](artifacts_rule_transfer/audits/independent_branches.json) · [Frozen data and checksums](artifacts_rule_transfer/manifest.json) · [Scorer](score_rule_transfer.py)

## Fixed comparison

S11 exposes the selected combination through `cube_vig="branch_net"`. For unlimited play it uses the reference network directly with both rules on and the static correction for the other Jacoby/beaver combinations. For matches it uses the 21-roll correction. The reference network and transfer formulas require no additional fitted weights. The two mixed unlimited settings and other match scores were outside this rollout panel. [Engine selector and scope](../../CUBE_VIG.md) · [Public API replay of the five settings](verify_native_rule_transfer.py)

Both public 1P cube-action APIs reproduced all 20,000 forecasts on the Windows CPU build. The maximum absolute error was 0.000000954 across the branches and 0.000000418 for optimal equity and vig. All offer, take and beaver decisions matched. On 96 evenly spaced benchmark turns per setting, mean wall time for a warmed, single-threaded scalar `branch_net` cube decision was 12 µs under either unlimited setting. At 2-away/4-away, 5-away/3-away and 3-away/7-away the respective means were 648, 628 and 714 µs. Janowski averaged 12–24 µs on the same positions. These desktop timings include the Python API call and score-dead positions. [Native parity report and timings](artifacts_rule_transfer/audits/native_branch_net.json)

The standalone mobile C API on this desktop completed all 20 one-ply checker and cube cases within its one-second request budget. The maximum numeric difference from Python was 0.00000012. At two plies, 18 of 20 cases completed and matched to within 0.00000049. Two match checker searches, at 5-away/1-away and 3-away/5-away, exceeded the budget. [Mobile parity suite](../../mobile/test_parity.py)

Run `python experiments/cube_vig/archive_rule_transfer.py replay` from the engine checkout to reproduce the tables from the saved forecasts and paired rollout branches. [Archive usage and data schema](artifacts_rule_transfer/README.md)

Use the existing 10,000 training, 2,000 validation and 4,000 held-out pre-roll occurrences. Keep board, player on roll, relative owner, current stake, source game and split. Evaluate all 4,000 test occurrences under the five conditions below. The two transfer estimators have no fitted parameters beyond the published reference network. The archived game distribution and repeated turns retain their original weight. The score comparison is conditional on that distribution.

| Condition | Roller away | Opponent away | Jacoby | Beavers |
|---|---:|---:|---|---|
| Unlimited reference | — | — | On | On |
| Unlimited alternate | — | — | Off | Off |
| Match | 2 | 4 | Off | Off |
| Match | 5 | 3 | Off | Off |
| Match | 3 | 7 | Off | Off |

All three match settings are pre-Crawford. Keep score-dead cubes in every denominator. For example, the holder of a 2-cube who is 2-away gains nothing by redoubling and the opponent cannot offer. Such a position has zero vig with a score-aware fixed-stake cubeless comparator.

## Predictions

Start from the published S11R2 network's no-double and ordinary accepted-double continuations under the reference rules. For each continuation add the target-rule Janowski estimate minus the reference-rule Janowski estimate. The **static** method evaluates both Janowski terms on the current board. The **21-roll** method evaluates all unordered dice outcomes, selecting the checker play under each branch's own rules and scoring the following cube opportunity from the next roller's perspective. Doubles have weight 1/36 and non-doubles 2/36. A forced pass retains the board, changes the roller and consumes the turn. Finished boards settle at the appropriate award.

Compute each correction in units of its branch. For match branches, use the score and stake when translating through the match equity table. Convert the corrected take value through match-winning chance back to root-stake normalized equity before comparing it with no double and pass. Both methods use the same cubeless S11 estimate in the target rules for the final subtraction. The reference-rule correction cancels for both methods. Verify that the published reference vig predictions replay to floating-point precision.

## References and scoring

Reuse the original four 144-trial batches per unique held-out state for the reference rules. Generate four equal paired batches under each alternative using the original state and replicate dice seeds. Use the published full-game cubeful policy and a separate, fixed-stake cubeless rollout under the target scoring. Pool branch equities over the four batches before choosing a legal root offer and response. Vig is optimal cubeful equity minus the cubeless rollout equity. The fresh schedule contains 62,512 state/replicate/rule combinations and has SHA-256 `64d42af860cfe26480f2e230006023c9a5a22e304c96010f43b3c18fbf0da350`.

Primary metric is vig RMSE on all 4,000 turns separately for each setting, with a 95% paired interval for static RMSE minus 21-roll RMSE from 10,000 resamples of whole source games. Positive differences favor the 21-roll correction. Report ordinary Janowski as a control. Secondary measures include mean absolute vig error, cubeful equity error, legal offer disagreements, and the paired difference on cube-live positions. Keep the two reference-policy halves for a rollout-noise check. Comparisons use the root's current stake in unlimited games and the score-specific normalized single-win/single-loss scale in matches.
