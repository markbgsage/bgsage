# Stage 14 full money benchmark

Only completed pairs appear here. Each covers 16,889 positions in 500 games,
including 14,693 checker and 2,842 cube decisions. Lower PR is better.
The gain is S13 PR minus Stage 14 PR. Intervals use 4,000 paired game resamples.
The rollout subset uses the 9,269 decisions with 3T or full rollout references.

| Level | Decisions | S13 | Stage 14 | Gain | 95% interval | S13 / Stage 14 blunders | Rollout subset gain |
|---|---:|---:|---:|---:|---|---:|---:|
| 1P | 17,535 | 1.1626 | 1.1323 | +0.0302 | -0.0024 to +0.0617 | 55 / 57 | +0.0489 |
| 2P | 17,535 | 0.8239 | 0.7710 | +0.0528 | +0.0101 to +0.0958 | 26 / 29 | +0.0486 |
| 3P | 17,535 | 0.4715 | 0.4083 | +0.0633 | +0.0332 to +0.0923 | 11 / 14 | +0.1409 |
| 4P | 17,535 | 0.4050 | 0.3332 | +0.0718 | +0.0342 to +0.1088 | 8 / 12 | +0.1991 |
| 1T | 17,535 | 0.3620 | 0.2987 | +0.0633 | +0.0238 to +0.1001 | 17 / 10 | -0.0231 |
| 2T | 17,535 | 0.2160 | 0.2696 | -0.0536 | -0.0872 to -0.0217 | 13 / 17 | -0.1278 |
| 3T | 17,535 | 0.1790 | 0.2467 | -0.0677 | -0.1012 to -0.0371 | 11 / 18 | -0.1249 |

Completed 7 of 8 levels. [Detailed results](full_results.json)
include checker and cube components, model hashes and the rollout-reference subset.
This is an accuracy run. See [the original timing comparison](README.md#speed) for latency.
