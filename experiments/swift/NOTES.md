# What changed in the engine

Stage 14 is an experimental decision player. It runs the S13 evaluator with
three additional small networks. Its cold-start cost includes loading
those weights. Its speed advantage comes from doing less work per turn
after initialization. There is no board lookup, evaluation cache populated
from the benchmarks, benchmark-specific routing or reduction in rollout
trials. The player uses only the live board, dice, cube state and evaluation
level. Its learning targets came from search, whole-turn teachers and
ordinary equity data. The networks have no JEPA component.

## Why a cascade

A joint checker and cube student with a single contact network fit the
existing native DCFN layout. It shared one ordinary-contact representation,
retained S13 race and deep models and used quantization-aware fine-tuning.
Its 1P score was 1.436 on the full unlimited benchmark. The auxiliary
outcome distributions were also poor approximations to S13. It was rejected.
The files [learn.py](learn.py) and [export.py](export.py) preserve that
experiment. None of the student's weights are used by Stage 14.

The next experiment used cheap position screening with an S13 error
correction. The first screen kept ten candidates and scored 1.226 at 1P.
Disabling the screen recovered 1.153, but cost more than S13. A stronger
screen brought PR to 1.166. In search the first screen improved 3P PR,
but floating-point embeddings and redundant conversion at every node made
3P and 4P slower. The final version keeps a wider root shortlist, learns
an independent value estimate for close contenders and uses fixed-point
sums inside search. Raw and intermediate panels are exploratory. Benchmarks
informed the engineering decisions. They are not untouched test sets.

## Training

[Distillation](distill.py) averages the large replay and wide whole-turn
teachers for 37,956,979 afterstates across 7,137,867 turns in two disjoint
unlimited partitions from DAgger rounds 5 to 10. The training split and
exclusions are described in [the teacher experiment](../turns/README.md).
Training mixes 80% teacher and 20% saved equity. The two screening models
also sample from the 101,938 extra legal turns generated from Bellman
positions. Training on the leading plays alone misses the poor moves
seen on high-branching rolls. Extra turns use one leading play and five
random alternatives with replacement. They mix the large teacher with S13.

[Training](cascade.py) minimizes within-turn equity error, absolute error
and expected regret. The first two phases use 20,000 and 18,000 updates
for the larger models and 12,000 each for the smallest screen. Quantized
models then get 7,200 updates with simulated activation and weight rounding.
Checkpoint selection uses objective loss on 14,042 development turns.
[Calibration](calibrate.py) compared an S13 correction with an independent
student. The latter had lower development regret blending 40% student and
60% S13 than the direct residual. The secondary ensemble weights at 2P
were guided by [a separate 128-game sweep](fusion.py) against S13 3P.
Those games count as development data. The 1T ensemble uses a fixed
quarter weight on a deterministic estimate to reduce sampling noise.

## Native execution

All three networks score a candidate board after the move, with cube
context. The learned ranking scores have meaning within a roll. Only the
close-call evaluator supplies a second estimate of absolute equity.

| Network | Input and architecture | Where it runs |
|---|---|---|
| Root screener (`sieve2`) | Board embeddings and 23 context features, 128 gated channels followed by 48 | 1P choice when there are more than 12 plays |
| Close-call evaluator (`absolute2`) | Board embeddings and 110 features, 256 gated channels, three residual blocks of width 128 | Up to three nearly equal 1P plays |
| Search screener (`screen1`) | Board embeddings with a precomputed cube ownership bias, 64 gated channels | Replies in multi-ply search and rollout play |

For example, with 32 ordinary contact moves at 1P, the first network
ranks all 32. Stage 13 scores 12. If only two plays are within 0.045,
the second network scores those two. The third network has no work on
that turn. At 3T, only the search screener of the three participates.

* At 1P, the screen evaluates every ordinary contact play using a 128-channel
  gated stem with folded point embeddings and a 48-channel gated layer.
  It keeps up to 12 moves. S13 evaluates those, then an independent
  256-channel stem and three 128-channel residual blocks score at most
  three contenders within 0.045 of the leader. The centered adjustment
  is bounded at 0.025 per candidate. Races and specialist backgame roots
  bypass this screen. Cube decisions use S13. Both players use the same
  choice-only native entry point. All-move analysis skips the shortlist.
* Inside the search a separate 64-channel gated model scores moves via
  signed 16-bit point embeddings. Each channel's scale bounds all 24
  point rows, four bar and off rows, and the largest cube-context bias.
  The accumulator uses AVX2. The final dot product returns to floating
  point. Larger networks use the native packed INT8 kernels and AVX-VNNI.
  [The original prototype](swift.h) ran inside an isolated source copy.
* Ordinary contact search screens up to eight replies at the first layer,
  two in the interior and six in rollout move selection. Existing race
  and specialist policies are retained. Changing the search changes
  which moves can be found, including in cube branches. Narrowing the
  search is a real accuracy tradeoff.
* At 2P, the player blends 35% of the full S13 1P move equity into
  the searched value. It uses 50% for no-double and accepted-double
  equities before comparing actions. At 1T it blends 25% of Stage 14's
  3P estimate with the rollout estimate. These extra evaluations run
  live and are included in the timings. The 1T comparison on 485
  decisions scored 0.216 before this change and 0.167 after it.
  No extra ensemble is used at 3P, 4P, 2T, 3T or full rollout.
* The [registered model](../../README.md#experimental-stage-14) leaves
  match play and the production default on Stage 13. Its 1P close-play
  correction changes the reported equity without changing Stage 13's
  outcome probabilities. The original [prototype](engine.py) exposed
  decisions only. The companion file contains all three networks.

## Interpretation

The main benchmark is partly self-referential. It uses S13's own 3P
choices on 8,266 decisions, and 3T or full rollout on the remaining
9,269. The independent-of-3P subset is more informative for comparing
3P search variants. These stronger references are still engine estimates,
and measurement against them is different from live win rate. The
small high-level panels are particularly sensitive to individual moves.
All comparisons reuse the same decisions for both players and score
doubles and takes separately. The intervals resample whole source games
4,000 times. They omit checkpoint, training-seed and repeated-experiment
uncertainty. The extra rollout-reference check samples one position per
game from outside the first 24 games of the shuffled main panel. It tests
close decisions, not population PR. It overlaps the larger 1P to 3P panels.
