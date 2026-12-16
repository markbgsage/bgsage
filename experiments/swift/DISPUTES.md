# Stage 14 vs S13 on saved rollout disputes

December 16, 2026. This analysis keeps both engines' choices fixed. It changes
which saved reference values judge those choices. The head-to-head experiment
measures points won under the actual playing policies separately.

## Disagreement counts

There are 16,889 positions and 17,535 scored decisions. A cube position can
have two decisions. We compare only the decisions actually scored. Each
disputed position in this run had one differing decision.

| Level | All positions | Checker | Double | Take | Of 5,791 full-rollout positions | Both choices rolled by S13 |
|---|---:|---:|---:|---:|---:|---:|
| 1T | 726 | 651 | 57 | 18 | 653 | 640 |
| 2T | 357 | 322 | 22 | 13 | 326 | 314 |
| 3T | 451 | 408 | 30 | 13 | 433 | 421 |

The union contains 1,187 unique positions. The players differed at one
depth on 908, two depths on 211 and all three depths on 68. Of the 1,187,
1,089 are full-rollout positions. On 20 distinct full-rollout positions
across the three depths the reference used a rollout for S13's move but
only 1P or 2P for Stage 14's move in at least one comparison. These cases
contribute 0.019 PR against Stage 14 at each level. Removing them still leaves
S13 ahead at 2T and 3T on the current reference.

## Different judges

S13 selected the close positions for its own deeper reference passes.
Even an accurately estimated S13 rollout values a continuation played
by S13. On the 3T reference tier S13 3T had zero error. Regrading the
same 17,535 decisions on the previous panel from bgsage commit `1796482`
changes the signs at 2T and 3T. Positive gains favor Stage 14.

| Level | Current gain | Previous reference gain | Previous paired 95% interval |
|---|---:|---:|---|
| 1T | +0.0633 | +0.1523 | +0.1000 to +0.2104 |
| 2T | -0.0536 | +0.0287 | -0.0056 to +0.0630 |
| 3T | -0.0677 | +0.0359 | -0.0077 to +0.0851 |

The earlier reference also used adaptive depth. Neither panel provides
a neutral estimate of absolute playing strength. As a cross-check, we
found the disputes for which both the S13 and XG caches contained full
rollouts of both selected actions. Each triplet below counts preferences
for Stage 14, S13 and ties, in that order.

| Level | Matched disputes | S13 preferences | XG preferences | XG mean equity gain per dispute, 95% interval |
|---|---:|---:|---:|---|
| 1T | 483 | 276 / 205 / 2 | 305 / 171 / 7 | +0.00223 (+0.00107 to +0.00361) |
| 2T | 242 | 82 / 160 / 0 | 121 / 119 / 2 | +0.00067 (-0.00043 to +0.00186) |
| 3T | 308 | 115 / 192 / 1 | 152 / 154 / 2 | -0.00079 (-0.00295 to +0.00082) |

These are selected close calls. The intervals use 4,000 paired resamples
by source game and omit uncertainty in the saved references. They do not
establish an edge at 2T or 3T under XG. The stronger n-ply benchmark
scores need not carry over to rollout play. The standalone 1P refinement
and 2P blend are absent in 3T, and the simulation applies its own six-move
screen repeatedly. This gives a plausible mechanism for different play.
Attributing a loss to that screen would require a controlled ablation.

[Regrade script](disputes.py) · [Detailed results](disputes.json) ·
[Local disputed actions](local/rollout-disputes.csv)

Run `python disputes.py` with the original position checkpoints, the old
Git object and a local copy of the XG rollout JSONL at `local/xg_rollout.jsonl`.
The results record the cache hash. Only actual rolled alternatives enter the
matched comparison. The XG columns in the CSV are blank for uncovered pairs.
