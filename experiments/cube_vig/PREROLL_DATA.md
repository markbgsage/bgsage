# Pre-roll population benchmark data

This benchmark estimates prediction error on a randomly selected nonopening turn in standard unlimited backgammon under the archived Sage self-play policy. A board that recurs during play contributes once per visit. The target is the roller's optimal cubeful equity minus their cubeless equity, both in units of the cube before any offer. The two reference evaluations play the position to the end using their respective checker policies.

## Population and split

The source is the 500 complete standard-start unlimited games previously used for the [checker population study](POPULATION.md). Sage's historical generator played Stage 9 at 3P, evaluated Jacoby and beaver rules, and executed offers as double/take or double/pass. Its opening procedure fixed the first seat and sampled two independent dice. The 408 games whose opener had unequal dice provide the ordinary opening-roll distribution between identical players. The 92 opening-doublet games are outside this benchmark.

The opening contest has different roll odds and no legal cube offer. Each subsequent turn is an ordinary pre-roll event, including when the opponent owns the cube and when the roller immediately doubles and receives a pass. A terminal checker play ends its game. No new turn follows it. Each of the 15,982 remaining turn starts matches exactly one previously reconstructed nonterminal checker endpoint. The board and owner flip into the new roller's perspective, the numerical stake stays the same, and the dice for the new turn are unknown. The predecessor's parent board, dice and occurrence ID are retained as context. The final played action at each turn is an audit annotation and must be withheld from predictors.

The split assigns whole games. Within each split the sample takes the original label-blind SHA-ranked checker occurrence draw and maps each selected occurrence to the next turn. The selection fractions below apply to the hash-randomized draw. Each occurrence has unit weight for an individual split's per-turn score. Across all three splits, weight each sampled occurrence by the reciprocal of its split's selection fraction. For a secondary equal-game estimand, divide that weight by the game's eligible turn count. Use games as the uncertainty clusters. [Sampling implementation](preroll_population.py) · [Source generator](../../scripts/benchmark_money.py)

| Split | Frame turns | Frame games | Sampled turns | Sampled games | State jobs | Selection fraction |
|---|---:|---:|---:|---:|---:|---:|
| Training | 10,480 | 266 | 640 | 222 | 627 | 6.107% |
| Validation | 2,395 | 62 | 192 | 55 | 190 | 8.017% |
| Test | 3,107 | 80 | 320 | 71 | 319 | 10.299% |

The 1,152 observations require 1,136 state jobs. Repeated occurrences within one split share a reference. Identical states in different splits receive independent trial seeds. Each split's natural opening frequency is preserved in expectation. The most frequent board in the census occurred 36 times after opening moves and appears five times in the draw. The 408 positions immediately after the opening move supply 35 sampled occurrences.

## Coverage and prior exposure

The census includes 5,700 centered, 5,213 roller-owned and 5,069 opponent-owned cube states. The draw contains 429, 349 and 374, respectively. Sixteen sampled turns end on a double/pass. A forced move preceded 197 sampled turns and a dance preceded 106.

| Split | Physical races in frame | Physical races in sample | Specialist network in frame | Specialist network in sample |
|---|---:|---:|---:|---:|
| Training | 1,744 / 10,480 | 110 / 640 | 467 / 10,480 | 41 / 640 |
| Validation | 417 / 2,395 | 43 / 192 | 113 / 2,395 | 7 / 192 |
| Test | 516 / 3,107 | 45 / 320 | 148 / 3,107 | 18 / 320 |

Physical race is a board property. The specialist count uses the physical neural-network route for a 1P pre-roll evaluation, including containment and the two-anchor backgame specialists. There are 66 specialist predictions in the draw and no snake-network predictions. Per-network estimates require enough independent games. The [sampling audit](artifacts/cube_vig_population_preroll/sample_qa.json) gives the full route, owner, stake, action and game counts for the census, draw and deeper-reference overlap.

The test and training draws share four unique states, covering five test occurrences. The unrestricted training census contains nine of the 320 test occurrences. Natural recurrences are part of the target. The frozen older difficulty-enriched cube-vig training set contains zero exact unlimited test states after matching roller timing, board, stake, owner and rules. Ignoring score, stake and rules in either board orientation, two of the 320 test boards occur among old training endpoints, or four when including old parent boards. Of the 320 held-out occurrences, 92 coincide with old test endpoints and 228 have no exact counterpart in any partition of that archive. Each received a fresh pair of rollout estimates. No source game crosses the new splits. These counts audit the available cube-vig fitting data. They do not establish the historical membership of the pre-trained evaluator's underlying training records.

## Higher-depth reference overlap

The earlier standard benchmark stored Stage 9 3P full-game cubeful checker rollouts for selected close decisions. The overlap match requires an identical parent board, actual dice pair, endpoint board, Jacoby and beaver rules, and the proper stage of the cube and its ownership. The archive must mark both the parent and candidate as full rollout. Exactly 362 occurrences meet those criteria, including 200 training, 59 validation and 103 test occurrences. Of the 103 test cases, 100 have the same historical game and turn, while the other three match equivalent states. One additional training occurrence matches the parent and endpoint but resulted from different dice and is excluded.

The historical post-move implementation evaluates the following roller's legal optimal cube action and negates that equity to the previous mover. For a comparison at the pre-roll position, negate the stored checker equity once. The archived cubeless estimate comes from the same cubeful-policy trials. It is a diagnostic for checker-policy effects. The new genuinely cubeless rollout supplies the benchmark's cubeless target. The historical adaptive batches used 1,296 paths per batch, a target standard error of 0.00255 and a 16-batch ceiling. The original standard archive omits constituent batch identities, cubeful standard errors and per-candidate definitive policy hashes. [Historical reference details](DATA.md) · [Matching and reference-only comparison](preroll_sample_audit.py)

The matched test panel contains 48 games, 22 physical races and four specialist-route positions. It covers 32.2% of the full test draw and overrepresents races relative to the full test draw's 14.1%. Any paired disagreement includes reference policy, model version, and Monte Carlo sampling differences. The selected overlap cannot estimate the population effect of changing search depth.

On the 103 matched held-out checker positions, S11R2 2P cubeful equity averaged 0.00291 below the historical 3P reference. The 95% whole-game bootstrap interval for the signed difference was -0.00533 to -0.00080. The root mean squared difference was 0.01709 (95% interval 0.01048 to 0.02432), and the mean absolute difference was 0.00941. The new independent cubeless label averaged 0.00377 below the cubeless estimate from historical cubeful-policy paths. [Paired reference differences and intervals](artifacts/cube_vig_population_preroll/depth_reference_qa.json)

A separate check matches 23 saved full-rollout cube decisions at the same board, stake, owner, historical game and turn, including six test occurrences. Ten also have archived checker references. Comparing the two ways of obtaining the same historical pre-roll equity gives a maximum absolute difference of 0.00548. The single overlapping test case differs by 0.00016. Five test positions in this direct cube comparison are additional to the 103 in the checker panel. Across all six direct-cube comparisons the new minus old signed mean was -0.00581 and the root mean squared difference was 0.01283.

## Reference policy sensitivity

The completed main held-out reference contains 307 no doubles, nine double/takes and four double/passes. Three of 320 actions changed between independent half-batch estimates. Vig standard errors had median 0.00514, 90th percentile 0.01297 and root mean square 0.00777. Across all 1,152 main and 96 replication occurrences, allowing the original cube proposer to drop an immediate beaver changed no estimated optimal root equity. It changed the counterfactual price of 354 main and 21 replication offers that were worse than playing on. Subsequent rollout decisions use the native beaver policy. [Main reference precision](artifacts/cube_vig_population_preroll/labels/reference_quality.json) · [Main beaver comparison](artifacts/cube_vig_population_preroll/beaver_response_qa.json) · [Replication beaver comparison](artifacts/cube_vig_population_replication/beaver_response_qa.json)

A blinded variance-reduction check used 16 training positions from 16 games, each with 576 trials per policy. Turning on variance reduction changed mean cubeful equity by -0.00209, mean cubeless equity by -0.01567 and mean vig by +0.01358. The 95% game-cluster interval for the vig change was -0.00838 to +0.03191. All 16 positions retained the same optimal cube action. [Paired variance-reduction measurements](artifacts/cube_vig_population_preroll/labels/vr_sensitivity.json)

## Independent current-policy replication

A second panel samples 128 fresh standard games played by the current S11R2 2P checker and cube evaluator on both sides. Seeded opening contests reroll ties and assign the high die to the starting seat. Cube offers are uncapped. Doubles, takes, passes and immediate beaver responses use the pre-offer stake, and a beaver retains the cube for the responder. Jacoby converts a gammon or backgammon into a single-point-per-cube win when the cube is still centered. A separate replay checked the starting side, dice, legal checker play, cube ownership, stake and final settlement for every game. Each seat won 64 of the opening contests. The 5,165 nonopening turns included 115 double/takes and 50 double/passes. No actual offer produced a beaver in these games.

The label-blind replication draw contains 96 distinct positions from 62 games, with a uniform selection probability of 96/5,165. Of the 96, 33 have a centered cube, 24 a roller-owned cube and 39 an opponent-owned cube. Of these, 19 are physical races and three are specialist routes. One naturally recurring position also appeared in the main population training draw. None appeared in its test draw, and none is an exact endpoint in the older difficulty-enriched training set under the same rules. Every replication position is test-only and receives four independent batches of 144 paths per policy with a fresh label seed. [Generation and rule execution](replication_games.py) · [Replication census and sample](artifacts/cube_vig_population_replication/manifest.json) · [Independent replay and overlap checks](artifacts/cube_vig_population_replication/sample_qa.json)

The 96 fresh references selected 94 no doubles and two double/takes. The action agreed between independent half-batches in all 96. The median vig standard error was 0.00562, the 90th percentile was 0.01800 and the root mean square was 0.01006. The independently rolled cubeless label differed from the cubeful-policy proxy by an RMS of 0.00752. [Replication reference precision](artifacts/cube_vig_population_replication/labels/reference_quality.json) · [Replication benchmark split and hashes](artifacts/cube_vig_population_replication/label_manifest.json)

## Final independent confirmation

After examining the 96-turn replication, a second prospective panel fixed the game count at 512, the sample size at 384 and the reference depth at four independent batches of 144 trials per policy. Both sides use current S11R2 2P for actual play. The game seed is 1794292371, the label seed is 428723151, and the SHA-ranked draw uses the independent key `confirmation-turn-draw-v1`. All eligible nonopening turns are sampled uniformly. The forecast parameters and primary comparison carry over from the prior model lock. [Fixed analysis plan](artifacts/cube_vig_population_confirmation/analysis_plan.json) · [Native policy, seeds and reference configuration](artifacts/cube_vig_population_confirmation/protocol.json)

All 512 generated games passed a replay of dice, cube actions, every legal checker move and final settlement. They contained 21,803 eligible pre-roll visits, 520 double/takes, 206 double/passes and one double/beaver/take. The 384 draws cover 256 games and 381 distinct states. There are 109 centered, 140 roller-owned and 135 opponent-owned cubes, 59 races and 29 physical specialist routes. Seven sampled states recur in the main training draw, two in its held-out draw and four in the 96-turn replication. No sampled state matches an endpoint in any split of the older difficulty-enriched cube-vig archive under the same timing, cube and rules. The frozen draw SHA-256 is `6a80a60941df0523b39a2fe31b7e653576fefbb54da1c63da2fbedea4a77636d`. [Confirmation draw and game hashes](artifacts/cube_vig_population_confirmation/manifest.json) · [Full replay and overlap audit](artifacts/cube_vig_population_confirmation/sample_qa.json)

All 1,524 independent state-batches completed. Their 384 occurrence labels contain 376 no doubles, five double/takes and three double/passes. Four actions differed between half-batches. Vig standard errors had median 0.00493, 90th percentile 0.01467 and root mean square 0.00891. Allowing a refusal of a hypothetical beaver changed no sampled optimal root equity. [Confirmation label precision](artifacts/cube_vig_population_confirmation/labels/reference_quality.json) · [Confirmation benchmark file and hashes](artifacts/cube_vig_population_confirmation/label_manifest.json)

## Reproduction

From the engine repository, generate the original cube and checker frames with `python experiments/cube_vig/population_sampling.py`, then run:

```text
python experiments/cube_vig/preroll_population.py freeze
python experiments/cube_vig/preroll_sample_audit.py coverage
python experiments/cube_vig/preroll_labels.py logs/cube_vig_population_preroll/draw.jsonl logs/cube_vig_population_preroll/labels
python experiments/cube_vig/preroll_population.py assemble
python experiments/cube_vig/preroll_sample_audit.py depth
```

All population outputs live under [the dedicated run directory](artifacts/cube_vig_population_preroll). The frozen draw SHA-256 is `b7d6971ebceedf958427e5fe9fa4d35c902b3e13b37fc748832c855953b56161`. The [sampling manifest](artifacts/cube_vig_population_preroll/manifest.json) pins its input files and companion census and state manifests. The completed [label manifest](artifacts/cube_vig_population_preroll/label_manifest.json) records the scoring dataset, split-file digests, native binary hash, network weights, reference policy, trials, seed and generator hash. The exported rows identify their group, timing, board, cube, stakes, sampling weights, probabilities, optimal root action, branch means, and paired Monte Carlo standard errors. All splits share the same schema.


To regenerate the fresh test-only replication using the current corrected native build, run:

```text
python experiments/cube_vig/replication_games.py --threads 2
python experiments/cube_vig/preroll_sample_audit.py replication --out logs/cube_vig_population_replication
python experiments/cube_vig/preroll_labels.py logs/cube_vig_population_replication/draw.jsonl logs/cube_vig_population_replication/labels --batches 4 --test-batches 4 --trials 144 --seed 2449676819 --workers 1 --threads 4
python experiments/cube_vig/preroll_population.py assemble --out logs/cube_vig_population_replication
```

The frozen replication draw SHA-256 is `d3a4d24780c6825d263e08c405a8ccad83eb545fca34b9d8c30b57df3ce6a7fa`.

To reproduce the final confirmation, run:

```text
python experiments/cube_vig/replication_games.py --panel confirmation --threads 2
python experiments/cube_vig/preroll_sample_audit.py replication --out logs/cube_vig_population_confirmation
python experiments/cube_vig/preroll_labels.py logs/cube_vig_population_confirmation/draw.jsonl logs/cube_vig_population_confirmation/labels --batches 4 --test-batches 4 --trials 144 --seed 428723151 --workers 3 --threads 9
python experiments/cube_vig/preroll_population.py assemble --out logs/cube_vig_population_confirmation
python experiments/cube_vig/preroll_sample_audit.py beaver_response --out logs/cube_vig_population_confirmation
```
