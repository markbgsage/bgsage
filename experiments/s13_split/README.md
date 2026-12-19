# Stage 13 truncated rollout branch comparison

December 19, 2026. Compared the Windows cp314 build at `06f4adb` with the branch-specific checker selection change. Both used `sl_s13_cubeful.dcfn`, 16 threads, seed 42, unlimited play, Jacoby and beavers. All equities are in starting-cube units.

## Reported 2–3 backgame

The positive checkers roll next with the cube centered at 1. Double/pass is +1.000000. Each table entry retains the perspective of the player on roll.

```text
[0,2,-2,-3,2,3,3,3,2,0,0,0,0,0,0,0,0,0,0,-2,-2,-2,-1,-1,-2,0]
```

| Preset | ND both builds | DT old | DT new | New action |
| --- | ---: | ---: | ---: | --- |
| 3P | +.792079 | +.930951 | +.930951 | Double/take |
| 1T | +.819908 | +1.129341 | +.971280 | Double/take |
| 2T | +.816530 | +1.145437 | +.971142 | Double/take |
| 3T | +.828813 | +1.170696 | +1.012141 | Double/pass |
| Full 3P | +.790898 | +1.164375 | +.937764 | Double/take |

The full run used 5,184 trials in four equal batches (seeds 42, 1729, 1234, 8471), 3P decisions with no late drop, and the normal rollout shortcuts. The new DT estimate has a sampling SE of .005655. The shorter 3T estimate still lies .012141 above the pass threshold at seed 42, with sampling SE .007364. These sampling errors exclude model and truncation bias. Single-position results are retained locally in `logs/s13_split_bench/retest.csv`.

### Why 3T still passes

We held the 3T play policy fixed and varied the number of trials and the point where play stops. A custom rollout with 360 trials at seven half-moves reproduced the preset to the displayed precision. With 1,296 trials on each of the four seeds above, the same seven-half-move estimate falls just below the pass threshold. Extending play lowers it further. Both sampling and the seven-half-move cutoff matter on this board.

| Half-moves | Trials | ND ± sampling SE | DT ± sampling SE |
| --- | ---: | ---: | ---: |
| 7 | 5,184 | +.819752 ± .001415 | +.993797 ± .001960 |
| 13 | 5,184 | +.814613 ± .002345 | +.977227 ± .003422 |
| To completion | 5,184 | +.809367 ± .004069 | +.960266 ± .005752 |

For reproduction, set `eval_level="rollout", n_trials=1296, decision_ply=3, late_ply=2, late_threshold=2, truncation_ply=3` and vary `truncation_depth` over 7, 13 and 0. The full 3P comparison in the first table uses `late_ply=3`. Each combined estimate is the mean of the four batches. Its standard error is the square root of the sum of their squared standard errors divided by four. The local batch results are in `logs/s13_split_bench/depths.csv`.

## Accuracy

The primary comparison uses every cube with an XG full rollout in the archived unlimited cache. The 282 positions come from 203 games. The cube was centered in 215 and owned by the player on roll in 67. XG ran 1,296 to 20,736 trials for each branch (median 3,978). This sample emphasizes close decisions. It does not estimate average PR across the whole benchmark.

MAE is mean absolute equity error against the XG rollout. Cube PR is 500 times the mean equity loss on the original benchmark's 282 double decisions and 150 take decisions. Lower values are better. Intervals are paired 95% bootstrap intervals for new minus old, with 4,000 resamples by source game. They omit uncertainty in XG's estimates.

| Level | DT MAE, old → new | 95% interval for change | Cube PR, old → new | 95% interval for change |
| --- | ---: | ---: | ---: | ---: |
| 1T | .04086 → .02170 | −.02649 to −.01306 | .8603 → .5228 | −.6169 to −.0791 |
| 2T | .03483 → .02135 | −.02069 to −.00741 | .6999 → .5568 | −.4185 to +.1076 |
| 3T | .03421 → .01760 | −.02359 to −.01054 | .7524 → .3714 | −.6189 to −.1722 |

DT moved closer to XG on 185, 165 and 179 positions and farther away on 84, 108 and 95, respectively. The rest were unchanged. The 2T mean signed error moved from −.00486 to −.01399 even as the absolute error fell. Its PR interval includes zero. On all three presets, ND equity was unchanged across the entire panel.

The [XG comparison](../../XG_COMPARISON.md) describes the archived analyses. This comparison uses all full-rollout cube records regardless of the current Sage reference tier. Matching requires decision key, game seed, board, decision type and dice where applicable. The cache was read locally. No XG session or new XG evaluation was needed.

## Backgames and branch consistency

For a separate check, seed 20261219 selected 24 distinct boards from the 3–2 backgame checker suite with both anchors and neither player on the bar. We set the cube to centered 1. The reported position is absent from this sample. For each board the baseline engine played 1,296 full trials starting after a take, with a 2-cube owned by the opponent, seed 9741, 3P dropping to 2P at half-move 2 and the usual 1P first reply. Doubling the resulting equity gives a comparison in original units. The median standard error was 0.01356. This check uses the same model and measures agreement with its full after-take policy.

| Level | DT MAE against full after-take simulation, old → new | Largest same-seed discrepancy, old → new |
| --- | ---: | ---: |
| 1T | .14633 → .03621 | .99923 → 0 |
| 2T | .14130 → .02627 | 1.12206 → 0 |
| 3T | .15992 → .02996 | 1.13390 → 0 |

For the same-seed check we ran each preset twice. First the build under test evaluated a legal cube action. Then the baseline build simulated just the post-take position with the same player on roll, the opponent owning the doubled cube and the same seed. We multiplied the standalone equity by two. In the uncapped setting we divided any reported beaver equity by two to recover the ordinary take. The fixed DT result matched exactly on all 918 comparisons (282 XG positions plus 24 backgames, three presets each). ND matched the old paired result exactly on all 918.

## Checker play

A smaller check sampled 48 positions from 43 games with at least two XG-rolled alternatives. We used the same seeded generator as the cube and backgame panels. The [existing XG scorer](../../scripts/benchmark_pr_xg_reference_all.py) charges an unmatched move the worst loss among XG's rolled alternatives. The joint comparison instead includes only positions for which XG rolled both picks.

| Preset | Checker PR, old → new | Joint positions | Joint PR, old → new |
| --- | ---: | ---: | ---: |
| 1T | .4353 → .4521 | 47 | .4159 → .4330 |
| 2T | .1392 → .1392 | 47 | .1250 → .1250 |
| 3T | .1218 → .1386 | 48 | .1218 → .1386 |

One play changed at each depth. XG valued the new 1T and 3T choices .00161 lower. For 2T, XG had no rollout of the old choice. This small sample does not establish the overall checker-play impact.

## Timing

Each Windows worker measured serial calls to the Python analyzer, with 16 internal threads. Four old/new pairs alternated which binary went first. Each pair used the same positions across builds and a different slice of the locked panel from the other pairs. We warmed each panel and preset outside the timed interval, excluded startup and file I/O, and averaged per-call wall time across all four blocks. These are single-position latencies on the samples shown. Small panels, thermal state and other machine activity limit precision.

| Panel | Preset | Positions | Old ms | New ms | New / old | Pair ratio range |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| XG cube | 1T | 192 | 10.06 | 11.84 | 1.176 | 1.10–1.33 |
| XG cube | 2T | 64 | 89.55 | 92.36 | 1.031 | 0.90–1.31 |
| XG cube | 3T | 40 | 336.68 | 389.48 | 1.157 | 1.05–1.24 |
| 3–2 backgame cube | 1T | 20 | 19.75 | 24.10 | 1.221 | 1.08–1.35 |
| 3–2 backgame cube | 2T | 12 | 217.47 | 272.43 | 1.253 | 1.09–1.62 |
| 3–2 backgame cube | 3T | 8 | 468.41 | 606.25 | 1.294 | 1.08–1.50 |
| XG checker | 1T | 40 | 47.32 | 50.17 | 1.060 | 0.87–1.24 |
| XG checker | 2T | 20 | 350.46 | 372.92 | 1.064 | 1.01–1.23 |
| XG checker | 3T | 12 | 1088.48 | 1487.88 | 1.367 | 1.03–1.56 |

Every timed choice and equity matched the corresponding build's accuracy run. All mean latencies rose. The 3T checker sample includes only 12 positions and one three-position block accounted for much of the increase.

## Reproduction

Run [benchmark.py](benchmark.py) from the engine root. Each binary directory must contain a matching `bgbot_cpp` extension. The XG cache is local and required to prepare the panel. Outputs are exclusive-create under `logs/s13_split_bench`. Use a fresh output directory for another comparison.

```text
python experiments/s13_split/benchmark.py prepare
python experiments/s13_split/benchmark.py evaluate --build logs/s13_split_bench/old --label old
python experiments/s13_split/benchmark.py standalone --build logs/s13_split_bench/old
python experiments/s13_split/benchmark.py reference --build logs/s13_split_bench/old
python experiments/s13_split/benchmark.py evaluate --build logs/s13_split_bench/new
python experiments/s13_split/benchmark.py summarize
python experiments/s13_split/benchmark.py timing --build logs/s13_split_bench/new --check new
```

SHA-256 prefixes for the measured inputs

| Input | Digest |
| --- | --- |
| `data/money_benchmark/xg_results/rollout.jsonl` | `55299e8ddd977d55` |
| `data/money_benchmark/benchmark.json.gz` | `e680fefe98993544` |
| `backgame_ref_positions/benchmark/32 backgame rollout.jsonl` | `c066d222490eb459` |
| `models/sl_s13_cubeful.dcfn` | `37fe7c598f82e99f` |
| Old cp314 | `3e8580932a87a168` |
| New cp314 | `a84a6dfd0362b2fc` |
