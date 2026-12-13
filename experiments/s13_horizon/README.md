# S13 backgame filtering and horizon valuation

2026-12-12. Compared with engine `985b85b` on the same local MSVC release build, 16 threads, CPython 3.14, original v6.3 Stage 13 weights. All runs used the same local reference files across builds. These files already contained local changes.

## What changed

- At each node in contact regimes 13–19, the engine scores all legal plays with the checker network before selecting moves. This covers 2P, deeper interior nodes, the rollout's 21-roll fan and the simulator. The fan routes each candidate using the resulting board. On ordinary positions the existing screen still applies. A normal starting position can reach a backgame later.
- At the search horizon, the engine evaluates cube options for the selected board. In classic backgames this uses the original network with explicit cube branches. In containment games and snakes it uses the dedicated cube networks. The checker targets in [the v6.3 trainer](../cubeful_net/train_s13_v63_final.py) preserve the prior model's per-turn mean. The cube networks learn absolute ND and take values.
- Applying dedicated networks to massive backgame leaves raised 2P PR from 2.919 to 3.193. Those leaves retain the checker value. Explicit 1P cube decisions inside rollouts use the same networks as standalone cube action. Standalone 1P checker rankings and weights are unchanged.
- In backgames a 2P cube search in a rollout uses the recursive evaluator. It does not reuse the checker scores for that cube value. The checker scores still supply the control variate.

## Snake 6–2

The [regression tests](../../tests/test_stage13.py) give the position and check move selection, batched outputs, recursive values and one-turn stratified truncation. For 22/16 18/16, centered cube, Jacoby and beavers, the mover's equity is the negative of the opponent's optimal cube value after the play. The opponent holds off at every tested depth. Seed 42.

| Level | Before | After |
| --- | ---: | ---: |
| 1P checker | +.446 | +.446 |
| 2P | +.101 | +.694 |
| 3P | +.432 | +.746 |
| 4P | +.128 | +.754 |
| 1T | +.298 | +.828 |
| 2T | +.631 | +.890 |
| 3T | +.559 | +.856 |
| Full 3P, 1,296 games | +.577 ± .022 | +.992 ± .017 |

Uncertainties are single standard errors. The full rollout now plays differently. Its result is conditional on those checker and cube policies. The filter change alone produced +1.089 ± .025. These simulations do not establish the true equity of the position.

Revaluing the same 72 five-turn paths under the 1T policy with a 1P, 2P or 3P finish gave .298/.606/.489 before and .828/.893/.860 after. With 360 seven-turn paths under the 3T policy the values were .438/.655/.559 before and .829/.893/.856 after. Residual disagreement remains even on matched paths.

## Absolute accuracy

Compare only identical checker moves chosen by both versions with rollout-grade references. The intersection is a selected sample. For cubes compare ND with the saved reference on all graded positions. Signed errors below are engine minus reference.

| Snake sample | Count | Mean absolute error before → after | Signed mean before → after |
| --- | ---: | ---: | ---: |
| 2P checker | 723 | .1814 → .1211 | −.0921 → −.0326 |
| 3P checker | 711 | .2003 → .1298 | −.0442 → −.0064 |
| 2P cube ND | 278 | .1455 → .0923 | −.1216 → −.0793 |
| 3P cube ND | 278 | .1936 → .1213 | −.1828 → −.1096 |

The same 3P checker measure on containment improved from .0440 to .0353. In the 3–1 and massive suites it rose from .0253 to .0267 and .0355 to .0397 respectively. Changes to move choice can improve PR while changing absolute accuracy in either direction.

## Decision PR

Use the reference decisions and scoring rules from `scripts/benchmark_money.py`, `benchmark_match.py`, `benchmark_pr_xg_reference_all.py` and `score_backgame_pr.py`. Each scored double and take counts separately. Filter-graded reference moves are included. The 3P standard and XG baseline numbers use the earlier local Stage 13 run with identical multi-ply code. The intervening two-anchor change only affected rollouts. Lower is better.

| Reference | Decisions | 2P before | 2P after | 3P before | 3P after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unlimited | 17,535 | 0.9114 | 0.9098 | 0.5455 | 0.5422 |
| Five-point | 18,292 | 1.0075 | 1.0129 | 0.5912 | 0.5825 |
| Unlimited XG | 17,527 | 0.7434 | 0.7384 | 0.4404 | 0.4268 |
| 21 backgame | 1,000 | 2.2354 | 2.2041 | 1.5718 | 0.8243 |
| 31 backgame | 1,001 | 2.0052 | 2.0282 | 1.4816 | 0.7592 |
| 32 backgame | 1,009 | 1.6665 | 1.6560 | 1.0006 | 0.8700 |
| 41 backgame | 1,002 | 1.4212 | 1.3386 | 0.8675 | 0.6640 |
| 42 backgame | 1,001 | 1.4794 | 1.4730 | 0.8383 | 0.7533 |
| 43 backgame | 1,002 | 1.5156 | 1.5007 | 0.8840 | 0.5742 |
| 51 backgame | 1,003 | 1.3769 | 1.3492 | 0.6919 | 0.6558 |
| 52 backgame | 1,002 | 1.1711 | 1.1866 | 0.7853 | 0.6483 |
| 53 backgame | 1,004 | 1.3314 | 1.3788 | 0.7594 | 0.5902 |
| 54 backgame | 1,003 | 1.5846 | 1.5419 | 1.1724 | 0.8942 |
| containment | 3,276 | 3.2664 | 3.0288 | 2.6418 | 1.8167 |
| massive backgame | 2,087 | 2.9187 | 2.9629 | 1.9296 | 1.7030 |
| snake | 1,476 | 15.1908 | 12.8472 | 13.6498 | 10.7603 |

Across the 13 backgame suites (16,866 decisions), weighted PR fell from 3.2635 to 3.0100 at 2P and from 2.5440 to 1.9353 at 3P. The largest 2P increase was 0.0474 on 5-3. Every 3P total improved.

Full PR comparisons cover 2P and 3P. The 1P evaluation code is unchanged. PR was not measured for 4P, the truncated presets or full rollouts in this experiment.

## Timing

Run [timing.py](timing.py) with `--full` against each build. These are mean milliseconds for a single centered cube action on fixed boards, using Jacoby and beavers. The panels use the same ordered sample of positions from the named references for each build, with smaller prefixes at higher cost. Sample counts for 1P through 3T were 36, 36, 24, 4, 10, 4 and 2. Runs at 1P and 2P repeat the sample 24 and 4 times. Small samples, caching and background load limit precision. These timings describe latency on this machine, not aggregate production throughput.

| Panel | 1P | 2P | 3P | 4P | 1T | 2T | 3T |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| snake | 0.005 → 0.004 | 0.175 → 1.027 | 0.847 → 3.060 | 5.078 → 65.711 | 9.357 → 52.998 | 76.976 → 356.543 | 229.974 → 1457.528 |
| 31 backgame | 0.004 → 0.004 | 0.122 → 0.291 | 0.707 → 2.066 | 9.639 → 78.167 | 11.134 → 27.268 | 74.377 → 154.375 | 253.642 → 612.761 |
| massive backgame | 0.004 → 0.005 | 0.137 → 0.237 | 0.933 → 3.091 | 7.301 → 19.239 | 14.120 → 24.211 | 106.588 → 170.078 | 200.924 → 275.745 |
| containment | 0.004 → 0.004 | 0.121 → 0.695 | 0.760 → 4.095 | 2.667 → 20.093 | 13.876 → 66.913 | 81.996 → 255.428 | 150.827 → 573.743 |
| money_benchmark | 0.005 → 0.005 | 0.130 → 0.127 | 0.909 → 1.033 | 10.430 → 9.564 | 10.556 → 10.640 | 53.957 → 41.837 | 115.038 → 98.451 |

The filter-only snake build measured 2.65 ms at 3P, 45 ms at 1T, 481 ms at 2T and 1,804 ms at 3T. Evaluating the entire legal set accounts for most of the additional cost. The relative cost depends strongly on how many legal plays survive the old filter and how long the position remains a backgame.

Full rollout measurements use 1,296 trials, seed 42 and 3P decisions for both sides. Each timing covers a single cube call, including both ND and DT branches. The classic example is the flipped 3–1 position in the timing script. The snake is measured after the chosen play. A whole checker comparison can roll out several candidates.

| Position | Before (s) | After (s) | Relative time |
| --- | ---: | ---: | ---: |
| Snake | 16.02 | 44.90 | 2.80× |
| 3–1 | 11.94 | 38.59 | 3.23× |
| Starting board | 22.56 | 26.99 | 1.20× |

A separate starting-board run in reverse order with the other benchmarks idle measured 26.52 s after and 22.14 s before. Although ordinary boards still use PubEval, full simulations can reach expensive backgames. The timings include all changes, including different simulated paths. They are not a guarantee for any one position.
