# Rollout and truncated rollout evaluation

A rollout plays a set of seeded trial games from a backgammon position. It estimates five cubeless outcome probabilities and their standard errors. A cubeful rollout also estimates the value of playing on, doubling and taking, or playing a checker move that gives the opponent the opportunity to double. A full rollout ordinarily ends at a terminal result. A truncated rollout evaluates the board after a configured number of half-moves.

Stage 13 and Stage 14 use the [direct cubeful driver](cpp/include/bgbot/direct_cubeful.h). See [cube decision rollout](#7-cube-decision-rollout) for how the branches share dice and choose checker plays. The implementation details of `RolloutStrategy`, `run_trial_unified` and the caches in [rollout.cpp](cpp/src/rollout.cpp) apply to Stage 12 and earlier models.

## 1. Goal

The three public calls answer different questions about the same game. Their board perspectives determine who acts first and whose equity appears in the result.

| Public analytics | Input perspective | Calculation |
| --- | --- | --- |
| `checker_play` | Player with known dice | Generate the legal post-move boards, screen them, and roll out the selected moves. Report a ranked list from this player's perspective. |
| `cube_action` | Player about to roll | Roll out no double (ND) and double/take (DT) on common dice. Compare those estimates with double/pass (DP) to select a legal cube action. |
| `post_move_analytics` | Player who just moved | Evaluate the opponent's pre-roll position with board, owner and match score flipped. Return probabilities and equity to the original player's perspective. |

The five probabilities are wins, gammon wins, backgammon wins, gammon losses and backgammon losses, in that order. Gammon probabilities include backgammons. With probabilities `(w, gw, bw, gl, bl)`, cubeless equity is `2w − 1 + gw + bw − gl − bl`. Reversing perspective gives `(1 − w, gl, bl, gw, bw)`. A cubeful equity includes the value of the cube under the supplied rules. [Public analyzer](python/bgsage/analyzer.py) · [Native result types](cpp/include/bgbot/rollout.h)

## 2. Full and truncated rollouts

One half-move is one player's roll and checker play. Half-move 0 is the first roll in a trial. A positive `truncation_depth` counts how many half-moves to play before evaluating the board. At depth zero the engine plays toward the end of the game with a safety limit of 200 half-moves. A trial reaching that limit uses the same board evaluation as a truncated trial. A completed game or a branch's pass settles the corresponding value sooner.

### Public presets

| Analyzer level | Trials | Half-moves | Checker at move 0 | Checker at move 1 | Checker from move 2 | Trial cube | Horizon evaluator |
| --- | ---: | ---: | --- | --- | --- | --- | --- |
| `truncated1` (1T) | 72 | 5 | 1P | 1P | 1P | 1P | 1P |
| `truncated2` (2T) | 360 | 7 | 2P | 1P | 1P | 2P | 2P |
| `truncated3` (3T) | 360 | 7 normally, 17 or 18 for deep backgame cubes¹ | 3P | 1P | 2P | Direct 3P → 2P at move 2, legacy 3P | 3P normally, 2P for the extension¹ |
| `rollout`, public defaults | 1,296 | To completion | 1P | 1P | 1P | 1P | 1P |

Here 1P denotes a static evaluation and higher ply counts denote lookahead. The second checker move uses 1P in all four presets. The 2T late checker threshold is 1 and the 3T threshold is 2. Stage 13 and Stage 14 use cube-aware checker play throughout. Their 3T trial cube depth switches from 3P to 2P at move 2. A full rollout configured with 3P checker and cube evaluators is distinct from the default full preset. [Preset construction](python/bgsage/analyzer.py) · [Configuration reference](#17-configuration-reference)

¹ Stage 13 v6.3 extends the 3T cube preset for unlimited games with gammons enabled and an uncapped cube or a cap of at least 2. The starting board must be classified as a deep backgame. The player behind in pips holds at least two of the opponent’s first three points. The separate massive-backgame class is excluded. Simulate through the original leader’s ninth play, at most 17 half-moves if the leader starts or 18 if the trailer starts. The final 2P search averages over the original trailer’s next roll. All cube branches use the same schedule, including a standalone evaluation after a take. The schedule stays fixed if an anchor breaks. Checker comparisons, matches, other presets, custom rollouts and Stage 14 retain their existing horizons. [Paired checks and benchmarks](experiments/s13_cutoff/README.md)

On the legacy driver the 1T ultra-late threshold is 2. The 2T, 3T and default full rollouts set it to 9,999. With default cube-aware checker play, that makes 1T choose by cubeless equity from move 2 and leaves 2T and 3T cube-aware at all seven moves. The cube decision itself uses the configured cube strength throughout.

Stage 13 and Stage 14 estimate cubeful equity directly. In the legacy driver, the opening checker and cube depths select one cube-vig estimator for the whole run. If either starts at 1P, the rollout uses the analyzer’s selected estimator (normally `branch_net` on S11). If both start deeper, it uses Janowski throughout, even after a scheduled drop to 1P. A child rollout is a deeper decision for this purpose. Thus legacy 1T uses the selected estimator and legacy 2T and 3T use Janowski, including their checker filters and 1P variance-reduction evaluations. [S11 cube vig](CUBE_VIG.md)

## 3. Stratified dice generation

Stage 13 and Stage 14 stratify the opening roll and reply. Each full block of 36 trials covers all ordered first rolls and 1,296 trials cover all 36 × 36 ordered opening pairs. From half-move 2, trial `t` draws one pair per half-move from `std::mt19937(seed + 2654435761 × t)` in 32-bit unsigned arithmetic. Both branches use this pair even after their boards diverge. Ending one branch leaves the other branch's dice sequence unchanged.

The legacy driver prepares an ordered dice pair for each trial index `t` and half-move `m`. A seeded `std::mt19937` shuffles permutations of the integers 0 through 35. The permutation table has six levels and 128 turn indices. For each level `i`, the engine initializes turns `i` through 127. It advances through each permutation from the first entry, swapping with a pseudo-random entry among the remaining entries.

For `m < 128`, start with `j = 0`. For each level `i` from 0 through `min(5, m)`, set `j = permutation[i][m][(floor(t / 36^i) + j) mod 36]`. The dice are `(floor(j / 6) + 1, (j mod 6) + 1)`. Every block of 36 opening rolls covers the ordered pairs once. With 1,296 trials the first two rolls are jointly stratified over all 36 × 36 ordered-pair combinations. A 360-trial batch has ten complete opening strata.

At half-move 128 and later a per-trial generator draws each die uniformly from 1 through 6. Its seed is `seed + 1000003 × t + 7` in 32-bit unsigned arithmetic. The strategy can reuse its prepared dice across endpoint calls, giving them common random numbers. `set_seed` invalidates the stored sequences. Each trial receives its dice by trial index, independently of which worker claims it. [Dice generation and dispatch](cpp/src/rollout.cpp)

## 4. Variance reduction (VR)

Each of the six doubles has weight 1 and each of the fifteen non-doubles has weight 2. The weights sum to 36. For Stage 13 and Stage 14, each branch estimates roll luck using its own 1P winner on the sampled dice minus its own weighted 1P mean over all 21 rolls, even when a deeper search chooses a different play. The opening roll is stratified and gets no correction.

The remainder of this section describes the legacy driver, which compares a static evaluation of the move played with a weighted static baseline over the possible rolls.

For each roll `r`, generate its legal candidates and select a 1P winner. Let `p[r]` be that winner's five probabilities in mover perspective. A forced pass uses the unchanged board. An exact terminal outcome takes precedence over a network evaluation. The baseline is `mean_p = Σ weight[r] × p[r] / 36`. Its ranking objective follows the trial's cubeful or cubeless selection mode, including the driving branch. A deeper checker policy can select a different move on the actual dice. In that case the engine evaluates the played move at 1P for the correction. The static baseline is an approximation to the deeper policy's expected play.

Let `d = played_p − mean_p`. On the starting player's turn add `d` to their accumulated probability luck. On the opponent's turn add `(−d.win, d.gammon_loss, d.backgammon_loss, d.gammon_win, d.backgammon_win)`. The scalar equity correction uses the difference of the two cubeless equities, positive on the starting player's turn and negated on the opponent's turn. At settlement subtract accumulated luck from the raw outcomes in starting-player perspective. The raw endpoint probabilities are board-clamped before correction. Corrected trial contributions can fall outside the interval from zero to one. After pooling all trials, S11 bounds the final five probabilities against the evaluated board and uses them for the reported cubeless equity. The standard errors come from the trial contributions before this final bound. Cubeful branch equities use their own rollout estimates.

Each unfinished cube branch has its own luck accumulator. For each roll in that branch, reverse the winner’s probabilities and cube state into the next roller’s perspective. Price the legal cube actions with the rollout's 1P estimator and return the negative of the next roller’s optimal normalized equity to the checker player. A terminal board settles at its actual award. Weight these post-move values over the 21 rolls and apply the same scoring rule and cube efficiency to the sampled play. In unlimited play the value is the cubeful equity multiplied by `current_cube / starting_cube`. In match play it is match-winning chance (MWC). Add the difference between played value and mean on the starting player's turn, and subtract it on the opponent's. Nonlinear cube conversion makes a weighted mean of branch values different from a conversion of the mean probabilities. [Trial implementation](cpp/src/rollout.cpp) · [Cubeful equity and Janowski conversion](MULTI-PLY.md)

The engine skips the move-0 correction when the number of trials is divisible by 36. With at least 288 trials it also skips odd half-moves at or beyond `ultra_late_threshold`. When VR is off, both luck accumulators stay at zero. A ready opening-reply entry and a matching later-board cache entry can supply the probabilities and indices for the 21-roll baseline.

## 5. The unified trial function

Stage 12 and earlier use `run_trial_unified` with a starting board, its pre-roll or post-move convention, the cube branches, a trial's dice sequence and the opening caches. On a pre-roll start the starting player moves on even half-moves. On a post-move start the board flips first, so the starting player moves on odd half-moves. During play the board, cube ownership and away scores refer to the player on roll. The following steps apply to that legacy driver. Stage 13 and Stage 14 use the [separate branch logic in section 7](#7-cube-decision-rollout).

1. **Resolve cube decisions.** Skip the opening half-move because its branch definitions already specify the opening cube action. From move 1, test eligible unfinished branches before throwing the dice. A pass settles only that branch. If all branches pass, obtain static pre-roll cubeless probabilities from the board where play stopped, apply the accumulated correction and finish.
2. **Generate legal boards.** Use `possible_boards_unsorted` to enumerate unique legal endpoints in first-seen order. Compute all 21 roll lists for an uncached VR mean, or the played roll where needed. For a ready opening reply, its entry supplies the game state and selection.
3. **Compute the VR baseline.** Obtain the 21 static selections and their probabilities, then form the cubeless and per-branch means. With VR disabled or thinned the trial proceeds directly to the checker choice.
4. **Play the sampled dice.** Apply the opening cache, shared reply, or checker strategy appropriate to the half-move. For a later base-level choice an available VR winner can supply the played index. The first unfinished branch drives the board when cube-aware selection is active. Evaluate the actual correction and add it to the starting player's accumulators.
5. **Settle or advance.** A terminal checker play produces the exact single, gammon or backgammon result. Settle unfinished branches at their respective cube values, then subtract the accumulated luck. Otherwise flip the board, reverse ownership and swap match away scores for the next half-move. Reaching the horizon invokes the truncation evaluator.

A match trial keeps its score-based checker values, variance reduction and settlements even after reaching the cap. In unlimited play the engine enables cube processing when at least one branch can still turn the cube. Each subsequent cube decision checks which branches remain unfinished and can legally double. Match legality and the match-equity tables separately handle score-dependent dead cubes. [Trial phases](cpp/src/rollout.cpp) · [Legality and scoring](cpp/include/bgbot/cube.h)

## 6. Position rollouts

`rollout_position` takes a post-move board and estimates cubeless probabilities and equity from the perspective of the player who moved. The opponent rolls first. The trials carry no cube branches. An already terminal post-move board returns its exact probabilities and equity with zero standard errors.

`cubeful_rollout_position` also handles a terminal board directly. Otherwise it flips the post-move board and cube owner and swaps the away scores. It calls the cube decision from the opponent's perspective, selects the opponent's legal optimal action, then negates that optimal normalized equity for the player who moved. It inverts the five cubeless probabilities from those same trials. The win standard error is invariant under inversion and the gammon/backgammon standard errors exchange sides. The chosen ND or DT branch supplies the cubeful standard error. A pass has zero cubeful standard error.

Public `post_move_analytics` uses this native cubeful position path when `cubeful_trial_moves` is enabled. With the switch off it takes a cubeless rollout and applies the static cube conversion to its mean probabilities. The public checker-play evaluator uses the native cubeful position result when a cube context is supplied. [Native position results](cpp/src/rollout.cpp) · [Python analytics](python/bgsage/analyzer.py)

## 7. Cube decision rollout

The starting player rolls first. **ND** retains the input cube and owner. **DT** starts at twice that cube with the opponent owning it. With a finite cap and a legal beaver, a third branch starts at four times the cube with the opponent owning it. At the cap only ND is needed. All branches see the same dice for each trial index and half-move. Their cube decisions and end times can differ. The engine pairs their results by trial index when estimating [the error of the equity difference](#13-statistical-aggregation-and-target-se-batching).

**Stage 13 and Stage 14.** Each branch chooses checker plays under its own cube state, starting with the opening roll and the cached 1P reply. For example, every reply can lose exactly one point to a cash on a centered cube, while keeping an anchor may be much better than breaking it after a take. Each branch uses the checker policy it would use in a standalone simulation from its starting cube. When the boards coincide, the engine can share candidate evaluation for the 21-roll variance reduction calculation. Each branch ranks its own candidates and can search its own top two. If the plays diverge, each branch continues on its own board with the same dice stream. A pass or bearoff ends only that branch. Each surviving branch evaluates its own board at truncation. ND supplies the reported cubeless probabilities and equity. [Branch regression tests](tests/test_stage13_rollout_branches.py)

For unlimited 1T, Stage 14 blends 75% rollout and 25% deterministic 3P estimates. It scales sampling errors by 0.75. In gammonless play with beavers it blends the response values before choosing between take and beaver. This adjustment applies after the simulation. [Stage 14 blending](cpp/include/bgbot/stage14.h)

**Stage 12 and earlier.** The legacy `cubeful_cube_decision` uses a single checker board per trial. The first live cube state drives checker play. Cubeless probabilities and equity come from that shared trajectory.

The public cube decision compares `ND` with `min(DT, DP)`. An offer requires a legal double and a strictly greater value for doubling, except when doubling is free (section 15). A take is selected at `DT ≤ DP`. If the player cannot offer the cube, ND determines the action even though the native routine computes a hypothetical DT value.

In unlimited play DP is +1 in units of the starting cube. With an uncapped cube, a beaver doubles the ordinary take value. Stage 13 and Stage 14 scale the DT standard error by the same factor. The legacy driver retains the ordinary take scale for that error. With a finite cap, the receiver chooses the cheaper legal acceptance at twice or four times the cube, or passes. The effective DT and its standard error come from the chosen acceptance branch. A cube already at its cap reports ND for both continuations. In match play the comparison uses MWC with the score-specific pass value, then converts the displayed actions and errors to normalized equity. [Cube-decision binding](cpp/pybind/bindings.cpp) · [Native branch simulation](cpp/src/rollout.cpp)

The legacy driver `run_cubeful_trials` also powers legacy recorded rollouts. It manages cached stratified dice, the opening prefill stamped with the caller's selection cubes, the worker pool, chunking, progress and cancellation.

## 8. Checker selection during trials

At half-move 0 the opening table uses the configured early checker evaluator. Its reply table uses the base evaluator for half-move 1. At subsequent half-moves `ultra_late_threshold` selects the base 1P evaluator first, then `late_threshold` selects the late checker evaluator, otherwise the early evaluator applies. The threshold values are half-move indices, including the opening roll.

On Stage 12 and earlier, when `cubeful_trial_moves` is enabled and a cube is active, the trial supplies the ordered active cube states to the multi-cube selector, subject to `cubeful_late_threshold`. The move selected for ND drives the shared board while ND is active. If ND finishes first, the remaining branch drives it. The precomputed opening and reply boards use the selection context supplied at prefill.

For a cube-aware VR mean, the production pair model selects its network from the pre-roll board. All 21 rolls share that board's encoded inputs and first-layer hidden sums. The evaluator applies the changed input columns for each legal move, clamps the resulting probabilities, and ranks the moves by the driving cube. Different rolls can produce the same board. A 256-entry table local to those 21 rolls checks full board equality before reusing an endpoint's probabilities and cube value. A collision simply replaces the entry. Each dice outcome keeps its own original move order and weight.

The evaluator retains the winner’s index, five probabilities and terminal result for each roll. Both the mean and the opening reply table use those results. A base-strength trial can reuse the sampled roll's winner when its checker policy agrees. A deeper checker that plays another move evaluates that move separately for its luck correction. The precomputed opening move stays authoritative whenever its cache is in use.

Terminal outcomes are exact. The fast path delegates when the database is present and the opponent is entirely home, since the move can enter database range. Cubeless selection, a blended network, a derived strategy, and a terminal pre-roll board also use the per-roll evaluator. Outside the shared fan, a single-network pair batch forms deltas from the first nonterminal sibling. The kernel applies differences in input order and computes a full forward pass at 64 changed features. Static neural cube-aware ranking breaks equity ties within `1e-6` by cubeless equity. The all-bearoff rule is in section 14. [Dice-fan evaluation](cpp/include/bgbot/rollout_vr.h) · [Trial selection](cpp/src/rollout.cpp)

Higher-ply checker play uses the multi-ply evaluator and an internal move filter of up to two moves within 0.03. Cubeless selection with a `MultiPlyStrategy` uses the cubeful tree with one dead cube. Within this tree the pair evaluator groups candidates by network and derives each candidate's input differences from the pre-roll board. A configured inner rollout uses its own selection path. A hybrid strategy can use a separate filter evaluator with the main base evaluator at leaves and for VR. [Checker and cube-aware selection](cpp/src/rollout.cpp) · [Candidate evaluator](cpp/src/strategy.cpp) · [Tree routing and evaluation](MULTI-PLY.md#6-checker-selection-within-the-cube-tree)

## 9. Cube decisions during trials

The `cube` evaluator governs eligible offers and take/pass decisions throughout the game. Its default depth is `decision_ply`. Checker late thresholds affect checker play; `cube_late` is accepted in the configuration and the trial chooses `cube` at each half-move.

- **1P.** Use mover-perspective pre-roll probabilities, exact from the bearoff database when applicable, and the board's cube efficiency. Evaluate each legally available branch using the configured cube-vig estimator. S11 supports `janowski`, `ridge` and `branch_net`. [Rules and parameters](CUBE_VIG.md)
- **N-ply.** Compute one set of static screen probabilities for the board. For each eligible branch, a 1P double admits the branch to deeper evaluation. A 1P no-double also gets a screen at zero cube efficiency if both sides have at most two checkers on the board, including the bars, and at least one side has at most 24 pips. A double on this second screen admits the branch. Evaluate admitted states together with the configured N-ply cubeful search and deep prefilter. The move-1 cube-decision cache can supply this result.
- **Nested rollout.** For each legally eligible branch call the configured inner rollout's cube decision on its board and cube. The child uses one worker, its own trial count, checker depth and horizon, and VR.

On a take multiply the branch cube by two and transfer ownership to the taker. On a beaver multiply by four and give ownership to the beaverer. A pass awards the current cube to the doubler. In match play update the match-winning chance of that outcome using the away scores; in unlimited play normalize by the starting cube. Apply the accumulated branch luck on settlement. [Cube decision modes and screens](cpp/src/rollout.cpp)

## 10. Opening and shared move caches

| Cache | Contents and lifetime |
| --- | --- |
| `Move0Cache` | One selected post-move board for each of the 21 possible opening rolls, shared across the trials of the position. A forced pass stores the input board. |
| `Move1Cache` | One reply table per first roll for trials with a second half-move. Each contains race status, mover probabilities, cube efficiency, 21 selected reply boards, winner indices, probabilities and terminal results, and weighted cubeless means. The selected reply supplies both the played move and its static probabilities. Cube-aware prefill flips the supplied cube states into the reply mover's perspective. |
| Move-1 cube decisions | Cache the escalated N-ply branch decisions separately for each first roll, with an active-branch mask and a fingerprint of each decision cube. The engine rechecks the cube context before consuming those values. |
| Later VR selections | One 2,048-slot direct-mapped table per rollout position when VR is enabled, `n_trials ≥ 288` and `truncation_depth > 2`. The base evaluator and database are fixed for its lifetime. |

The VR table uses a board hash to locate a slot. A hit requires equality of the full board, ordered selection cubes and efficiency. Each cube comparison includes value, owner, both away scores, Crawford status, Jacoby, beaver, cap and efficiency override. A slot publishes the winner’s index, probabilities and terminal result for each of the 21 rolls. Workers compute normally on a collision or an unpublished entry. On a hit, the trial generates only the sampled roll's legal boards in the same dice order used to store its indices. It still accumulates all 21 probability and cube-value contributions in roll order.

Opening entries use atomic empty, computing and ready states. Readers acquire a published entry. An on-demand worker can claim an empty entry or wait for its owner. In a parallel single-batch cube decision the caller reserves the opening slots before dispatch. A worker computes a first roll and its dependent reply table, then can start trials once all prefill assignments have been claimed. Other workers can still be completing different rolls. The cubeless path and target-SE batched cube path complete prefill before their trial loop. [Cache structures](cpp/include/bgbot/rollout.h) · [Publication and reuse](cpp/src/rollout.cpp)

## 11. Truncation evaluation

After the last checker move, the trial board has already flipped to the next roller. A live cubeful trial at depth greater than 1P passes that pre-roll board and all unfinished cube states through one serial `cubeful_equity_nply_multi` traversal. The traversal returns branch values and cubeless probabilities together. Invert the latter to the last mover's perspective and clamp them against that player's post-move board. Unlimited branch equities scale by the branch cube over the starting cube. Match branch results convert to MWC at the branch cube and score before the starting-player perspective and luck correction are applied.

For cubeless truncation, use an exact post-move database lookup when the last mover's board is in range. Outside that range an N-ply horizon uses the pre-roll tree with a single dead cube and inverts its probabilities. A 1P horizon evaluates the last mover's board directly. At a 1P horizon the next player can still offer the cube before rolling. For each active branch, score that player’s optimal legal action from the inverted last-mover probabilities. Express the result in starting-player units and subtract the branch’s accumulated luck. When all branch cubes are structurally dead, the trial can use its corrected cubeless value scaled to the basis cube. [Horizon evaluation](cpp/src/rollout.cpp) · [Multi-ply tree](cpp/src/cube_eval.cpp)

## 12. Parallelization

Trial dispatch uses the persistent multi-ply worker pool. An explicit positive `n_threads` is limited to the number of trials. With automatic selection, use hardware concurrency with a minimum of one. For a native truncated N-ply configuration with automatic threads and `parallelize_trials = false`, use one worker. The public Python rollout analyzer enables trial parallelism. Searches and nested rollouts inside a trial use one worker.

Each active trial or opening generator owns its legal-move buffers until it finishes using their board indices. If the checker or cube policy starts a child rollout on the same worker, the child uses a separate buffer. Sequential calls on that worker reuse an idle allocation. This applies to opening candidates, reply tables and later half-moves.

In a parallel full rollout, an idle worker claims one game at a time. This balances short games against games that take many turns or need expensive checker searches. Truncated rollouts claim one trial when there are fewer than 32 trials per worker and eight otherwise. Workers draw the dice stream assigned to the original trial index, write their result to that index and reduce in index order. Parallel full-game progress updates occur every `max(8, floor(trials per batch / 100))` completed paths and at the end of each batch. A single-thread cubeless rollout can accumulate directly. [Rollout scheduling](cpp/src/rollout.cpp)

Dispatch clears thread-local hybrid and cubeful search caches at operation boundaries. Hybrid cubeless and all-dead-cube recursion use distinct keys in a shared position table. It allocates its two million entries on the first operation that needs them and retains the storage across calls. Dispatch clears populated entries at the occupancy threshold. [Worker pool and search caches](MULTI-PLY.md)

When requested, the public checker interface combines trial progress across candidate moves and reports individual promotion progress. Calls without a progress callback skip the Python reporting bridge. Workers test the cancellation flag between claims in either case. Once the workers return, cancellation raises `RolloutCancelled`. The Python adapter translates the native exception and checks cancellation between candidate evaluations. [Python progress and cancellation](python/bgsage/analyzer.py) · [Native binding](cpp/pybind/bindings.cpp)

## 13. Statistical aggregation and target-SE batching

For a corrected per-trial observation `X`, accumulate the sum and sum of squares in double precision. For `N` trials the reported mean is `ΣX/N` and the standard error is `sqrt(max(0, ΣX²/N − mean²)/N)`. This estimates sampling dispersion under the chosen checker policy, cube policy and horizon.

Each probability, scalar cubeless equity and ND/DT branch has its own standard error. The reported cubeless equity can be obtained by applying the linear equity formula to the mean probabilities. Its error uses the per-trial equity observations, which preserve covariance among probability components. Match branch statistics accumulate in MWC; display conversion scales the standard error by the local slope of `mwc2eq`. DP is deterministic for a given cube and score.

Cube rollouts report `equity_double_gap_se` for `equity_dt - equity_nd` in starting-cube equity units. It measures the paired difference for the selected acceptance (take or beaver), before comparing it with a pass. If the opponent passes, the relevant comparison with DP has error `equity_nd_se` because DP is fixed. Non-rollout analyses return `None` for the gap error.

Stage 12 pools the ND and acceptance cross-products across all trials, including target-SE batches. For an uncapped beaver, the gap uses twice the ordinary take even though the legacy DT error stays on its original scale. Stage 13 v6 accumulates corrected differences within first-roll groups, using the same sample variance and incomplete-block fallback as its branch errors. A complete one-turn enumeration has zero sampling error. A separately simulated capped beaver uses matching trial indices and seeds. In match play the paired MWC difference is scaled to equity at the original cube and score.

For the public `cube_action` on a custom Stage 12 rollout, `target_se > 0` selects native target-SE batching. `n_trials` becomes the batch size. Prefill the opening caches once, then generate new stratified dice for each batch `b` with the unsigned 32-bit seed `seed + b × 0x9E3779B9`, starting at `b = 0`. Accumulate individual trial moments across all batches. After each complete batch test the pooled **ND** standard error in its native units (starting-cube units in unlimited play, MWC in match play). Stop at or below the target or on reaching `max_batches`. Native results expose `n_batches`, `total_trials` and `se_converged`. For fixed-budget runs the public binding selects the single-batch path. The native cubeful position call used by checker play and public post-move analytics uses one batch per invocation. [Aggregation and batch stopping](cpp/src/rollout.cpp) · [Public binding dispatch](cpp/pybind/bindings.cpp)

## 14. Bearoff database and neural evaluations

The contact encoder derives hit counts and pip loss for the 21 dice rolls from
point masks. The CPU path uses direct entry calculations when a checker is on
the bar. On AVX2, off-bar rolls are evaluated in vector lanes. Both paths
produce the same network inputs. Higher-ply trial searches group surviving
moves by network and use the pre-roll board at that tree node as the common
neural base for its dice rolls. The tree prepares the base's hidden sums
once and computes predictions for the candidate endpoints. When a candidate
leaves the opposing checkers in place, the contact encoder reuses their
one-sided features. Each trial runs its own searches serially. [Feature encoding and tree evaluation](MULTI-PLY.md#6-checker-selection-within-the-cube-tree)

With a loaded one-sided bearoff database, the base evaluator used for rollout leaves and VR can return exact in-range probabilities. A cubeless static roll ranks terminal candidates by their result, in-range candidates by database equity and other candidates by NN equity. An all-bearoff cube-aware roll uses exact post-move probabilities to price the next roller’s cube decision for each cube state. It keeps the first candidate with the largest resulting equity. At a mixed cube-aware boundary, the wrapper delegates the whole ranking to the base strategy. A selected winner in range still receives its exact probabilities when the VR evaluator scores that board. The public checker output also uses exact database probabilities for an in-range endpoint.

Probability clamping uses the board the evaluation describes. Once a side has borne off a checker, set its gammon and backgammon loss probabilities to zero. In a race, if that side has no checker on the bar or in its opponent's home board, set its backgammon loss probability to zero. Apply both rules symmetrically. Stage 13 and Stage 14 also report no backgammon chance in a race when the checkers in that home board always get out in time. Terminal positions have exact 0/1 outcome probabilities. Clamping a static or horizon input precedes cubeful conversion and VR subtraction. [Bearoff strategy](cpp/src/bearoff.cpp) · [Board clamping](cpp/include/bgbot/strategy.h) · [Neural evaluator](cpp/src/neural_net.cpp)

## 15. Match play

Match cubes carry both away scores and the Crawford flag. A perspective flip swaps away scores and player/opponent ownership. For a pre-roll value, reversing perspective maps MWC `p` to `1 − p`; differences in MWC reverse sign. Terminal and pass outcomes use the match equity table at the awarded points. Normalized public equity uses the win and loss anchors at the supplied cube and score.

Cube legality includes ownership, the cap and Crawford/score rules. Doubling is free when losing at the current cube already costs the player the match, as for the trailer after the Crawford game. Stage 13 and Stage 14 then cap ND at DT and offer on a tie, so the player waits only when too good to double. They also value a position with a free double at least as highly as the same game without the cube ([Multi-ply search](MULTI-PLY.md), section 5). Rollouts with earlier models always offer after the Crawford game. Jacoby applies only to unlimited play with the rule enabled and the cube centered. A single win, gammon and backgammon otherwise pay one, two and three times the current cube. Beaver treatment is specific to unlimited play. [Cube rules](cpp/include/bgbot/cube.h) · [Match equity tables](cpp/src/match_equity.cpp)

## 16. Best move selection via rollout

Public checker analytics first scores every legal post-move board at 1P. With a positive `prefilter_threshold`, keep all candidates strictly within that equity distance of the leader. If several survive, rescore them at 2P. Apply the final equity window and move cap to the highest available screening level. The public default final filter keeps up to five moves strictly within 0.08. With the loose filter disabled, use the final window and cap on the original 1P scores.

The analyzer ensures two rollout candidates when its fallback pool permits and includes any legal `force_boards` supplied by the caller. The cubeful wrapper scores survivors with their native post-move rollout equity. Other moves keep their 2P or 1P screening results. If a shallow move becomes leader after the cubeful sort, roll it out, re-sort and repeat until the leader has a rollout result. The final order is descending equity, then descending cubeless equity, then lexicographic board order. Each move reports its evaluation level and `equity_diff = move_equity − best_equity`. [Public filtering, promotion and ranking](python/bgsage/analyzer.py)

The native strategy interface also supports selecting from an existing candidate batch. Cubeless `best_move_index` applies its configured filter to base equities and rolls out the survivors when more than one needs comparison. `best_move_index_cubeful_multi` ranks static candidates for each supplied cube and takes the union of its per-cube shortlists. If the union contains several survivors, it runs a cubeful position rollout for every survivor at every supplied cube and returns a winning index per cube. These operations serve strategy callers, including nested trials. [Native selection interfaces](cpp/src/rollout.cpp)

## 17. Configuration reference

| Native `RolloutConfig` field | Default | Meaning |
| --- | --- | --- |
| `n_trials`, `truncation_depth` | 36, 7 | Games per position or batch, and horizon in half-moves. Depth zero requests a full game. |
| `decision_ply`, `truncation_ply` | 1, −1 | Early checker depth and horizon depth. A horizon depth below one inherits `decision_ply`. |
| `late_ply`, `late_threshold`, `ultra_late_threshold` | −1, 20, 2 | Late checker depth (inherit `decision_ply` when unset), first late half-move and first base-only half-move. |
| `checker`, `checker_late` | unset | Per-purpose strategies. An unset late override uses an explicit `checker` or the effective late depth. |
| `cube`, `cube_late` | unset | An unset `cube` inherits `decision_ply`. In-trial take/pass uses `cube` throughout. |
| `cubeful_trial_moves`, `cubeful_late_threshold` | true, 0 | Select by branch cubeful equity up to the threshold. Zero inherits `ultra_late_threshold`. |
| `filter` | `TINY` (5, 0.08) | Outer native checker shortlist. Internal trial multi-ply strategies use the two-move, 0.03 filter. |
| `enable_vr`, `seed` | true, 42 | Enable corrections and initialize the stratified dice generator. |
| `n_threads`, `parallelize_trials` | 0, false | Native automatic worker selection and its truncated N-ply parallelism switch. |
| `target_se`, `max_batches` | 0, 50 | Fixed budget at zero target, or ND-SE target and batch cap for cube decisions. |
| `cancel_flag` | null | Optional shared atomic cancellation flag. |

`TrialEvalConfig` selects the checker or cube evaluator for a purpose. `ply` defaults to zero (inherit). Setting `ply ≥ 1` selects static or multi-ply search. Positive `rollout_trials` selects a child rollout, taking priority over `ply`. Child defaults are `rollout_depth = 5` and `rollout_ply = 1`, with one worker, VR and seed 42.

Python's `BgBotAnalyzer(eval_level="rollout")` defaults to 1,296 trials, depth zero and ultra-late threshold 9,999. Its `parallel_threads` argument maps to native `n_threads`. The default loose public checker prefilter is 0.15 for 2T and 3T. For full rollouts it is `max(0.15, filter_threshold + 0.05)`; for other custom truncated configurations and 1T it is disabled by default. The public constructor exposes the custom rollout and the fixed presets separately. [Native configuration and result types](cpp/include/bgbot/rollout.h) · [Public constructor](python/bgsage/analyzer.py)

For both Stage 13 and earlier models, a positive `parallel_threads` overrides
`BGBOT_MULTIPLY_THREADS`. With neither set, the analyzer uses the OS CPU count
(minimum two). A nonempty invalid or nonpositive environment value selects
one rollout worker. Individual algorithms may cap the number of active workers.

To check which INT8 implementation a loaded Stage 13 model selected, use
`from bgsage import DirectCubefulAnalyzer` and inspect
`DirectCubefulAnalyzer().engine.uses_avx_vnni`. On x86-64, false means
the AVX2 fallback. The generic Linux GCC wheels check AVX-VNNI at runtime.

## 18. Recorded rollouts

### Stage 13 and Stage 14

`BgBotAnalyzer.record_paths` routes direct models to the [native Stage 13 recorder](cpp/include/bgbot/direct_cubeful.h). It plays one branch from the cube supplied by the caller. It shares the stratified dice, cube screen, 21-roll variance reduction and top-two checker search with ordinary direct rollouts. The simulator records each play and up to five alternatives including the selected play, ordered with the selected play first. Ordinary direct rollouts skip this data collection.

In classic backgames, containment games, snakes and massive backgames (contact regimes 13 through 19), S13 scores all legal plays at 1P before pruning. The 2P evaluator, interior search nodes and 21-roll rollout evaluator bypass PubEval on these boards. A move that gives up an anchor or breaks a prime can change specialists, so the rollout evaluator routes each candidate by the resulting board before applying the 0.030 top-two cutoff. This includes the first reply cache and recorded paths. Each new position determines its own filter. Ordinary contact retains the fast screen.

At a search horizon, the checker network picks the play. S13 v6.3 then evaluates the next player's cube options explicitly in classic backgames, containment games and snakes. The latter two use the dedicated cube networks trained against absolute rollout values. Massive backgames retain the checker continuation score at multi-ply leaves because substituting the dedicated network increased PR. In-trial static cube decisions and 1P truncation use the same dedicated networks as standalone cube action. Backgame 2P cube searches use the regular recursive evaluator to keep the checker scores used in variance reduction separate from the backed-up cube values. See the [accuracy and timing results](experiments/s13_horizon/README.md).

The initial roll has display-only luck. Its reply uses the 1P reply policy. Later moves use the configured checker depth, capped at 2P in a six-point bearoff. Every checker decision uses the cube after the step's cube action. `cand_ply` identifies the depth of the equity. Candidate probabilities retain the 1P head when the search rescores equities. The recorded branch ends on a pass, and a separate continuation supplies cubeless accounting. The array format, perspectives and units below are shared by both engines.

To replay both sides of an unlimited cube decision at centered 1, record ND at centered 1 and DT at opponent-owned 2 with `basis_cube_value=1`. Use the same board, trial count, seed, rules and evaluation settings for both calls. Pair by trial index and half-move because the branches can play different moves and have different lengths. For each recorded game, subtract the sum of valid roll luck from its raw result before computing the DT−ND difference.

### Legacy rollout driver

`record_paths(pre_roll_board, branch_cube, basis_cube, progress)` plays `n_trials` trials of **one** cubeful branch and keeps every game: each half-move's cube action, dice and play, the decision values the engine used, the top candidate plays as the engine scored them, and the roll luck. It runs through the same driver as section 7, with one recorded branch template and one continuation template, and the opening prefill stamped with the recorded cube alone. Python: `BgBotAnalyzer.record_paths(board, cube_value, cube_owner, *, basis_cube_value, away1, away2, is_crawford, jacoby, beaver, max_cube_value, progress_callback)`, which returns flat numpy arrays; its docstring lists every field with its shape, dtype, perspective and unit. Fixed-seed tests cover cube, checker and position rollouts with recording off. The fixtures include the next roller’s cube option in static checker scores and roll-luck values. [Regression cases](tests/record_paths_regression_cases.py)

**Inputs and preconditions.** The root cube decision is the caller's: `branch_cube` is the cube after it (a double/take from a centred 1-cube is a 2-cube owned by the opponent) and `basis_cube` the cube before it, which normalises money values. Half-move 0 has no cube check, as in a cube decision. The call requires `truncation_depth = 0`, `ultra_late_threshold ≥ 200`, `cubeful_late_threshold` zero or at least 200, VR, cube-aware trial moves, `n_trials` a multiple of 36, N-ply checker and cube evaluators, and a cube below any specified cap. Both unlimited and match play accept a finite cap. It raises `std::invalid_argument` (Python `ValueError`) otherwise. So every half-move after the first plays at the configured strength, computes the VR fan and selects by the recorded branch's cube.

**Continuation after a pass.** When the recorded branch is passed, the game ends: its cubeful result is final and step recording stops. The board plays on under the continuation branch, which takes the doubled cube owned by the taker, for the trial's cubeless accounting only. Its roll luck accumulates in `cl_cont_luck`. The trial's cubeless outcome `cl_raw` is that of the finished game, or the static pre-roll estimate if the continuation is itself passed. This is what the two-branch decision does with DT after ND is passed, so the recorded cubeless chances are ordinary played-out ones.

**Roll luck.** Each step records the luck of the roll, not of the play: the cubeful 1P value of the actual roll's VR-fan winner minus the fan's weighted mean, and the same difference of the five probabilities, signed into the starting player's perspective exactly as the accumulators add them. Roll luck has zero mean given the position at any checker depth. Section 4's luck values the move actually played, which at 2P and 3P is not always the fan's winner. Where the played board is the fan's winner, the two are bit-identical, so with 1P checker play and no bearoff database a recorded game reproduces the ND branch of section 7 trial for trial. (With the database, a 1P trial plays an all-bearoff roll by the raw network while the fan ranks it by exact database equity, so the engine's play luck differs there.) The opening roll runs no VR at stratified trial counts. Step 0 instead takes values computed once per opening roll: the start board's VR fan gives a display-only luck, and each opening play supplies its 1P probabilities and a value that includes the next player’s cube decision. The prefill writes a roll's row before it publishes that roll's opening entry, and in the parallel driver trials start before every roll is published, so a trial reads its step 0 only after acquiring its roll's published entry, whichever rule chose the play (a forced play or a dance skips the opening cache and waits for it there). Its luck is flagged invalid; summed over all trials it is zero.

**Decision analytics.** A cube step records the access flag, the action (none, no double, double/take, double/beaver, double/pass), the cube before and after, the ND/DT/DP values the decision used with the mover's pre-roll probabilities, and its depth: 1 for a 1P decision or an unescalated screen, N for a screen escalated to the N-ply cube search, 255 for an unescalated screen on exact bearoff probabilities. Each static checker score includes the next roller’s legal cube option. A checker step records up to five candidates, the played move first, then the rest of the final field and then the screened-out moves, each group best first. Each candidate carries its board, cubeful value, probabilities and depth: 1, N, or 255 for exact probabilities (a terminal or database board). The sources follow the selection: an N-ply choice reports `MultiPlyStrategy::best_move_index_cubeful_multi_scored`, which copies out the survivors' full-depth equities and tree probabilities and the rest's 1P screen values without changing the pick; the opening play's scores come from the same call in the prefill; a 1P choice, the 1P reply table at half-move 1 (stamped with the cube from before that turn's decision) and forced plays are scored by the base network's batched 1P evaluation under the cube and efficiency they were chosen with, with exact database probabilities for in-range boards when the bearoff database is loaded (tagged 255), the evaluator the step's own probabilities use, so the played row agrees with them. A 1P trial plays an all-bearoff roll by the raw network (see Roll luck above), and its pick stays first there even where the database values another candidate higher. A dance is one legal play, the unchanged board.

**Perspectives and units.** `raw`, `luck`, `luck_cl`, `value_after`, `cl_raw` and `cl_cont_luck` are in the starting player's perspective: money points per basis cube, or that player's MWC. `raw − Σ luck` over steps 1 onward is the trial's variance-reduced value. Boards, cube decisions and candidates are in the mover's perspective: money equity per current cube (DP = +1), or the mover's MWC. A trial ends by bear-off (winner, multiplier, Jacoby single), by pass (the cube before the offer and the offered cube) or at the 200-half-move cap (the horizon estimate). Traces are indexed by trial and written only by the worker that claims it, so results are identical at any thread count. [Recorder and driver](cpp/src/rollout.cpp) · [Scored selection](cpp/src/multipy.cpp) · [Python wrapper](python/bgsage/analyzer.py) · [Tests](tests/test_record_paths.py)
