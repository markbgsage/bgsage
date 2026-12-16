# Stage 14 decision engine

December 16, 2026 · isolated `experiment/jepa-1p` worktree · bgsage `0c4b3be`

Use [the registered model](../../README.md#experimental-stage-14) for new
work. Stage 14 is the model formerly called Swift. The original research
directory, manifests, scripts and archived result keys retain the names
`Swift` and `scoutE` so the measurements remain traceable.

The [companion file](../../models/sl_s14_search.s14) adds 1,863,116 bytes
to Stage 13. [Packaging](pack_stage14.py) checks the three original weight
hashes. The [native implementation](../../cpp/include/bgbot/stage14.h)
loads the networks once per engine. The [decision replay](verify_stage14.py)
matched every saved prototype choice on 16,889 positions each at 1P, 2P
and 3P, plus 200 at 4P, 80 at 1T, and 24 each at 2T and 3T. The smaller
checks test the integration. They do not replace the full PR panels.

**Use the [full-panel recalculation](FULL.md) for PR comparisons.** It
reports each level only when both players have scored all 17,535 decisions.
The original smaller panels below are retained for historical comparison.
The [audit by reference depth](reference_tiers.json) separates the 8,266
decisions graded by S13 3P, 3,363 by S13 3T and 5,906 by S13 full rollouts.
That last set concentrates on close calls. All three tiers use S13 as
the reference, so these scores measure agreement with that benchmark.

**Faster in all eight timing comparisons. Keep S13 in production.** Stage 14
improved the full unlimited benchmark at 1P through 4P. None of those
gains reached the requested 0.15 PR deployment threshold. Stage 14 1P
scored 1.132 and the original sub-0.5 goal at that speed remains open.

## 3T head-to-head against Stage 13

Stopped at the user's request on 2026-12-16. [The saved sample](duel_partial.json)
contains 48,579 of the 50,000 planned games. Stage 14 won 24,344 to
24,235 and gained 630 raw points. The fixed S13 2P dice control attributed
572.80 points to luck. Equal weighting of the 24,300 and 24,279 games
opened by each player gives **+0.00118 adjusted points per game** for
Stage 14 (SE 0.00130, approximate 95% interval −0.00136 to +0.00372).
There is no clear winner. Longer games can be underrepresented at cutoff.

Both players used 3T with four threads, Jacoby enabled, beavers disabled
and a cube cap of 1024. The fixed control used the difference between
the observed roll and its expectation, with coefficient one. It had no
role in choosing either player's moves. The [game runner](duel.py) used
separate processes for the two policies. The saved games were checked
against the scheduled seeds, opening sides, payouts and luck arithmetic.
Per-game receipts remain local. Leave this run stopped.

## Registered model timing

[Four paired passes](time_stage14.py) used alternating order and the same
Release build on the local i9-14900F with AVX-VNNI. These numbers are
median milliseconds per request for the mixed checker and cube workloads
listed under [Speed](#speed). Checker requests use `choose_move`.
The small 3T workload comprises six checker choices and one cube action
per pass. These times measure latency only.

| Level | S13 ms | Stage 14 ms | Speedup |
|---|---:|---:|---:|
| 1P | 0.04185 | 0.03388 | 1.24× |
| 2P | 1.250 | 0.978 | 1.28× |
| 3P | 13.25 | 10.27 | 1.29× |
| 4P | 39.81 | 32.07 | 1.24× |
| 1T | 49.92 | 29.13 | 1.71× |
| 2T | 303.62 | 173.97 | 1.75× |
| 3T | 755.62 | 493.22 | 1.53× |

## Complete truncated rollouts

AWS Batch ran both players at each depth on all 500 games. One interrupted
task succeeded on retry. All 2,872 results were available after 11 minutes
and 52 seconds from the start of the task upload. Independent scoring
reproduced all six PRs. Both players matched their earlier Windows choices
on all 465, 75 and 57 overlapping positions at 1T, 2T and 3T respectively.
The speed column uses the separate [local timing runs](#speed).

| Level | S13 | Stage 14 | Gain | 95% paired interval | Local speedup |
|---|---:|---:|---:|---|---:|
| 1T | 0.3620 | 0.2987 | +0.0633 | +0.0238 to +0.1001 | 1.56× |
| 2T | 0.2160 | 0.2696 | −0.0536 | −0.0872 to −0.0217 | 1.69× |
| 3T | 0.1790 | 0.2467 | −0.0677 | −0.1012 to −0.0371 | 1.40× |

The 1T improvement came from the decisions graded at 3P. On the 5,906
decisions graded by full rollouts, the 1T gain was −0.0163 with a 95%
interval of −0.0894 to +0.0436. On those same decisions Stage 14 lost 0.1235
at 2T and 0.1430 at 3T. The deeper regressions persisted when we excluded
every decision graded by S13 3T. The 2T loss was concentrated in checker
play. At 3T both checker and cube PR rose.

[Player](engine.py) · [Experimental design](NOTES.md) · [Reproduction](REPRODUCE.md) · [Aggregate evidence](results.json)

The original Windows [prototype archive](local/Swift-player.zip) includes the
tested extension, Python runtime code, S13 and the three additional
networks. Extract to a new folder and follow `START.md`. It uses Python
3.14, NumPy and an AVX2/F16C x64 CPU. The ZIP was tested from a separate
extraction with the project Python path removed. The learning code, raw
data and benchmark answers are unnecessary for play. The ZIP and model
artifacts remain local and ignored by Git. Use [bundle.py](bundle.py)
to rebuild it from the local outputs.

## Original unlimited money PR runs

Lower PR is better. Each double and take counts as a separate decision.
The main suite contains 500 games. The longer runs use smaller subsets
in a deterministic, shuffled game order.

| Level | Games | Decisions | S13 | Stage 14 | S13 minus Stage 14 | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---|
| 1P | 500 | 17,535 | 1.163 | 1.132 | +0.030 | −0.002 to +0.062 |
| 2P | 500 | 17,535 | 0.824 | 0.771 | +0.053 | +0.010 to +0.096 |
| 3P | 500 | 17,535 | 0.472 | 0.408 | +0.063 | +0.033 to +0.092 |
| 4P | 24 | 717 | 0.470 | 0.273 | +0.197 | +0.046 to +0.363 |
| 1T | 16 | 485 | 0.212 | 0.167 | +0.045 | +0.002 to +0.093 |
| 2T | 3 | 80 | 0.267 | 0.159 | +0.107 | Too few games |
| 3T | 1 | 60 | 0.046 | 0.197 | −0.151 | Too few games |

Differences use unrounded scores. The 4P estimate of 0.197 fell to 0.072
on the full panel. The original 3T loss comes
from one different move costing 0.0181 equity. No cross-level rankings
should be inferred from these different samples.

S13 3P is the reference on 8,266 decisions. It scores zero error there
by construction. On the remaining 9,269 decisions with 3T or full
rollout references S13 scored 0.892 and Stage 14 0.751. The 3P gain was
0.141 with a paired interval of 0.086 to 0.194. On all 17,535 decisions the
3P checker component fell from 0.432 to 0.354 and the cube component
rose from 0.677 to 0.688. The full-panel 1P gain is consistent with noise.

The number of decisions losing more than 0.080 equity rose at all three
depths. S13 had 55, 26 and 11 such decisions at 1P, 2P and 3P respectively.
Stage 14 had 57, 29 and 14. Lower average loss came with more large errors
in these runs. A useful next experiment would train the screen to flag
uncertain decisions and widen the shortlist only there. Measure missed
contenders and large errors separately from mean PR before deployment.

### Paskogammon

This secondary panel contains 2,561 decisions in 50 games. Both shallow
levels cleared the requested threshold here. The 3P point estimate
regressed, with an interval spanning zero.

| Level | S13 | Stage 14 | S13 minus Stage 14 | Paired 95% interval |
|---|---:|---:|---:|---|
| 1P | 2.142 | 1.943 | +0.199 | +0.063 to +0.358 |
| 2P | 1.645 | 1.419 | +0.226 | +0.087 to +0.365 |
| 3P | 0.839 | 0.864 | −0.025 | −0.159 to +0.094 |

### Additional rollout checks

These small checks sampled one position per game with a full-rollout
reference, excluding all games in the 4P sample. They focus on close
decisions, so keep them separate from the game samples above.

| Level | Games | Decisions | S13 | Stage 14 | S13 minus Stage 14 | Paired 95% interval |
|---|---:|---:|---:|---:|---:|---|
| 3T | 48 | 51 | 0.171 | 0.531 | −0.360 | −1.079 to 0.000 |
| Full, 1,296 trials with 1P play | 12 | 12 | 0.900 | 0.658 | +0.241 | −0.482 to +1.011 |

All 45 checker decisions had equal scored error at 3T. One of the six
cube decisions cost Stage 14 0.0367 equity and accounted for the entire
regression. The full rollout accuracy sample contained checker decisions
only. Neither sample is sufficient to establish a strength advantage.

## Speed

Median wall-clock milliseconds per request across three sequential
paired passes, with alternating engine order and fresh processes. The
same player-facing calls were used for PR and timing. Each aggregate
includes the listed number of checker choices and cube requests.
Both engines used the same native extension, CPU dispatch, dice seeds,
trial counts, thread counts and per-level workloads. All 24 paired
timings favored Stage 14. The isolated build with the neural filters
disabled reproduced stock S13 1P and 3P PR.

| Level | Checker + cube requests | Threads | S13 ms | Stage 14 ms | Speedup |
|---|---:|---:|---:|---:|---:|
| 1P | 6,500 + 975 | 1 | 0.0422 | 0.0326 | 1.29× |
| 2P | 1,150 + 172 | 1 | 1.264 | 1.078 | 1.17× |
| 3P | 140 + 21 | 1 | 13.23 | 9.46 | 1.40× |
| 4P | 35 + 5 | 12 | 30.46 | 25.14 | 1.21× |
| 1T | 45 + 7 | 12 | 41.83 | 26.84 | 1.56× |
| 2T | 12 + 2 | 12 | 349 | 207 | 1.69× |
| 3T | 6 + 1 | 12 | 672 | 480 | 1.40× |
| Full, 1,296 trials with 1P play | 6 + 1 | 12 | 3,357 | 2,305 | 1.46× |

These are warm decision times on the local i9-14900F with AVX-VNNI.
The 1P checker interface returns only a choice. At 1P the unchanged
cube call measured about 6% slower in isolation. The higher levels
retained the cost of generating ordinary analysis results, including
both calls of a blended evaluation. Accuracy runs with multiple processes
were separate. Short high-level timing panels give only a preliminary
speed estimate. Other CPUs, match play, capped play, all-move 1P
analytics and full rollouts with deeper decision settings are untested.
