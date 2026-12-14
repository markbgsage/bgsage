# Retraining net 00 (purerace) on Sage-played rollouts

Hand-off notes for training a replacement pure-race net on a GPU machine. Everything
needed is in this repo: the data and its rollouts, the current weights, and the scripts.
It follows `ATT_RACE_RETRAIN.md` (net 05, the first net in S11R3) step for step; read
that first if anything here is unclear. The winner joins net 05 in S11R3.

## Why net 00

Net 00 is `models/sl_s9_purerace.weights.best`, byte-identical to the Stage 6, 7 and 8
pure-race nets: 100 hidden units, the raw 196-input (Tesauro) encoding, trained in
Stage 6 on GNUbg's race corpus (`purerace-train-data`, 516,818 rows, GNUbg rollout
targets). It has never seen a target that Sage played. In 1-ply checker play it values
every candidate of every pure race outside the bearoff database (in a race the pre-move
board and the candidate select the same net), and it values every race an N-ply search
or a rollout's truncation reaches.

In the head to head against XG 1-ply (S11R2, 20k games each, every disagreement judged
at 3T; per-net tables in `ATT_RACE_RETRAIN.md`'s appendix), net 00's checker plays cost
**+0.0018 ± 0.0002 ppg with the cube and +0.0010 ± 0.0001 cubeless**: after net 05 the
largest net by points lost with the cube, and third without. Its loss per decision is
modest (0.55 / 0.47 milli-points); it adds up because the net plays many decisions (1.4
a game with the cube, 2.2 without) and XG disagrees with it on 31-32% of them. By the
side to move's pip count before the move, the cubeless loss splits 16% at 1-30 pips, 18%
at 31-60, 35% at 61-90 and 31% at 91+: two thirds of it is in races the side to move is
more than 60 pips from finishing.

There is no second round this time. Net 05 needed continuation positions because its
in-filter positions turn into positions it had never been trained on; a race stays a
race, so the positions a race decision leads to are race decisions the harvest already
samples.

## The data

All files are in `data/`. Rollout rows are 26 board ints followed by the cubeless
probabilities W Gw Bw Gl Bl, post-move: the side that just moved is positive and the
opponent rolls next, the NN's output convention, so the rows are training targets as
they stand.

| File | Rows | Role |
|---|---:|---|
| `s11-purerace-rollout` | 250,000 | **Training set.** Candidates of pure-race decisions in cubeless S11R2 1P self-play |
| `s11-purerace-benchmark-rollout` | 20,000 | **Benchmark -- never train or checkpoint on it.** The same, from games on a separate seed stream |
| `s11-purerace-general-rollout` | 102,886 | Optional guard: a fixed 20% sample of the GNUbg race corpus (GNUbg targets), the data net 00 was trained on |

Variance reduction leaves a probability slightly outside [0, 1] in 2.3% of rows (never
beyond -0.0021 or 1.0005; mostly a backgammon column at -0.0001, otherwise W, Gw or Gl
where the outcome is near certain), as in every other rollout pile.

Each `*-data` file (the boards alone) has a `.meta.jsonl` sidecar, one row per line:
game seed, half-move, dice, the pre-move board, the candidate's 1-ply rank and equity,
both pip counts of the pre-move board and its pip bucket. The benchmark scorer needs the
benchmark's sidecar.

How they were made (2026-12-06):

* `scripts/harvest_purerace_positions.py` (master seed 2026120700): 100,000 cubeless
  self-play games for the training set and 10,000 for the benchmark, S11R2 1-ply on both
  sides; about 3.5 minutes on 8 processes. A decision is in the filter when its
  pre-move board is a pure race the one-sided bearoff database does not cover (the
  database values those exactly, so the net never does). Kept per decision: the move
  played plus up to two more candidates within 0.08 of it, leaving out bearoff-database
  candidates and finished games. The training games gave 1,152,575 in-filter boards
  from 5.6M decisions.
* Both sets are drawn to a fixed mix of the side to move's pre-move pip count, the
  shape of the head-to-head loss above rather than of play (most race decisions are
  short races): **15% at 1-30 pips, 20% at 31-60, 35% at 61-90, 30% at 91+**. Whole
  decisions are drawn, so a decision's candidates stay together: 100,401 decisions in
  the training set, 8,007 in the benchmark.
* No training board (in either orientation) occurs in the benchmark or in the
  `s11-att-race-*` sets, so the att_race sets' pure-race rows could be added as extra
  training data without double counting. No benchmark board occurs in the GNUbg race
  corpus either; 397 training boards do.
* `scripts/rollout_backgame_positions.py` in the parent repo, the same recipe as net
  05's: S11R2 plays every trial, 5,184 paths, 3-ply checker play for the whole game
  including the second half-move (`--move1-full-ply`), VR on, PubEval move prefilter,
  no cube. All 270,000 positions went as one run (`4cbdf170fd75`): 5,400 tasks of 50
  positions on AWS Batch Spot, 512 workers, 23 minutes from launch to the last result,
  zero errors, roughly **$55** at the fleet rate of the net 05 run (~$138/h). Per
  position a race rollout cost about a sixth of a contact one.
* `scripts/extract_general_purerace_rows.py --data-dir <Dropbox bgsage/data>` for the
  guard (the GNUbg corpus is git-ignored; only the sample is committed). Rows are kept
  by a salted hash of the board, independent of the trainer's holdout split.

## Baseline: S11R2 on the new benchmark

`py -3.14 scripts/score_purerace_benchmark.py` with the shipped net, all 20,000
positions (2026-12-06):

| Measure | S11R2 |
|---|---|
| **ER, 1-ply** | **12.67** |
| mean abs prob error W / Gw / Bw / Gl / Bl | 0.0019 / 0.0022 / 0.0002 / 0.0058 / 0.0012 |
| decisions with 2+ candidates in the benchmark | 6,509 |
| decision loss, x1000 per decision | 0.89 |
| 1-ply pick not the rollout-best | 20.2% |

ER is mean |1-ply cubeless equity - rollout equity| x 1000 per position, the same scale
as the trainer's holdout ER. There is one routing here, not two as on the att_race
benchmark: every benchmark board selects net 00 whether the net is chosen by the
pre-move board or by the board itself. "Decision loss" compares, within each decision,
the candidate 1-ply ranks first with the rollout-best of the candidates the benchmark
kept (top 3 within 0.08), so it is a lower bound on the real checker-play error.

By the side to move's pip count before the move:

| Pips | Positions | ER | Decisions | Decision loss | Pick not the best |
|---|---:|---:|---:|---:|---:|
| 1-30 | 3,000 | 14.87 | 803 | 0.53 | 12.0% |
| 31-60 | 4,000 | 15.49 | 1,341 | 0.68 | 13.1% |
| 61-90 | 7,000 | 10.44 | 2,361 | 0.89 | 21.9% |
| 91+ | 6,000 | 12.31 | 2,004 | 1.16 | 26.2% |

The decision loss climbs with the pip count, the same shape as the head-to-head loss
against XG. The largest probability error is the gammon loss of the side that just
moved (Gl): the net misjudges how often a side that trails badly gets gammoned. Positions
with gammons in play (rollout Gw + Gl >= 1%, 49% of the benchmark) score 14.66, the rest
10.76. By 1-ply rank, ER is 14.41 / 11.74 / 11.42 for ranks 1 / 2 / 3: the candidate the
net ranks first is the one it most often overvalues, which is why the decision loss is
worth watching beside the ER.

On the guard rows (its own training data) the shipped net's ER is about 14.

## Training on the GPU machine

### Setup

As for net 05: pull the repo at or after the commit that added this file, build
`bgbot_cpp` with CUDA into `build/`, Python 3.14 with numpy. The trainer is
`scripts/run_s11_containment_sl.py`, the recipe every Stage 11 specialist used (GPU SL,
20k epochs at alpha 3.1 then 60k at 1.0, 2,500-epoch chunks at batch 4096, best-holdout
checkpointing on a deterministic 10% of the rows). It now takes `--n-hidden` and
`--n-inputs`, which default to the contact nets' 400 and 244; **the pure-race net needs
`--n-hidden 100 --n-inputs 196`**, or the warm start will not load. (Checked here: the
trainer's 196-input batch encoding reproduces the shipped net's own evaluations, to the
engine's fast-sigmoid precision.)

### Round 1: the new rows alone

```
py -3.14 scripts/run_s11_containment_sl.py --init-from models/sl_s9_purerace.weights.best --n-hidden 100 --n-inputs 196 --family-data s11-purerace-rollout --out-prefix sl_purerace --tag r1
```

### The guarded run

Recommended alongside round 1, and more important here than it was for net 05: net 00
values every race any search or rollout reaches, not only the ones 1-ply play reaches,
and the benchmark measures only the latter. The guard keeps the GNUbg corpus in view:

```
py -3.14 scripts/run_s11_containment_sl.py --init-from models/sl_s9_purerace.weights.best --n-hidden 100 --n-inputs 196 --family-data s11-purerace-rollout --extra-data s11-purerace-general-rollout --out-prefix sl_purerace --tag r1g
```

The family is already about 70% of the rows, so the default `--family-weight 1` is
enough. The printed `gen=` ER must not end well above its starting value (the "initial
ER" line is the shipped net's); if it rises, the net is trading its old territory for
the new. Prefer the guarded net unless round 1 is clearly better on the benchmark.

### Optional: a wider net

100 hidden units is small for 250k rows of good targets. Stage 5's pure-race net has 200
on the same 196 inputs (`models/sl_s5_purerace.weights.best`, same GNUbg data), so a
wider warm start costs nothing to try:

```
py -3.14 scripts/run_s11_containment_sl.py --init-from models/sl_s5_purerace.weights.best --n-hidden 200 --n-inputs 196 --family-data s11-purerace-rollout --extra-data s11-purerace-general-rollout --out-prefix sl_purerace --tag h200g
```

It doubles the cost of every race evaluation, and races are a large share of what
rollouts and deep searches evaluate, so it has to win clearly to be worth it.

### Evaluate every candidate the same way

```
py -3.14 scripts/score_purerace_benchmark.py --purerace-weights models/s11_diag/sl_purerace_r1g.weights.best --json r1g.json
py -3.14 scripts/score_purerace_benchmark.py --purerace-weights models/s11_diag/sl_purerace_h200g.weights.best --purerace-hidden 200 --json h200g.json
```

This puts the candidate in net 00's slot of S11R2, leaves the other 23 nets unchanged,
and scores the 20k held-out positions. Compare with the baseline above: the ER and the
decision loss, then the pip-bucket rows (the long races are where the head-to-head loss
is), and the guarded run's `gen=` ER for the races the benchmark does not cover.

### Installing a winner

S11R3 (`stage11r3`) is the experimental model that collects every retrained net, so the
new net goes into it, not into a new model:

1. Copy the chosen `.best` to `models/sl_s11r3_purerace.weights.best`.
2. Add it to `stage11r3`'s overrides in `python/bgsage/weights.py`, beside net 05's:

   ```python
   "overrides": {"att_race": "sl_s11r3_att_race.weights.best",
                 "purerace": "sl_s11r3_purerace.weights.best"},
   ```

   and add net 00 to the entry's comment (its benchmark ER and decision loss). For a
   200-unit net also change the entry's `"hidden"` to `(200,) + (400,) * 23`.
3. Do NOT change `PRODUCTION_MODEL`. Commit the weights, the registry change and the
   benchmark JSONs, and push.

The head to head against XG 1-ply then runs on the PC that has XG, on seed 2026120501
under new cohort names. Paired with the 2026-12-06 S11R3 cohorts, which played S11R3
with net 05 alone, the difference is net 00 alone; paired with S11R2's, it is both nets.
The harness reads a model's nets from the registry whenever it judges a cohort, so the
judging of those earlier cohorts must be finished before this change is pulled there.

## Result: net 00 in S11R3 (2026-12-07, experimental)

Two candidates were trained on an RTX 4070 SUPER (both at once, ~45 and ~40 minutes),
both on the new rows alone. The guarded run and every other use of the GNUbg race rows
were dropped on purpose: net 00's replacement learns from Sage-played rollouts only.

* **r1**: the shipped net 00 (100 hidden), holdout ER 11.87 -> 8.55.
* **h200**: Stage 5's pure-race net (200 hidden), holdout ER 10.56 -> 8.23.

The benchmark, all 20,000 positions, each candidate in net 00's slot of S11R3:

| Measure | S11R2 / S11R3 before | r1 (100h) | h200 (200h) |
|---|---:|---:|---:|
| **ER, 1-ply** | **12.67** | **9.29** | **8.81** |
| mean abs prob error W / Gw / Gl / Bl | 0.0019 / 0.0022 / 0.0058 / 0.0012 | 0.0017 / 0.0017 / 0.0040 / 0.0005 | 0.0015 / 0.0016 / 0.0038 / 0.0004 |
| gammons in play / no gammons | 14.66 / 10.76 | 11.46 / 7.20 | 10.95 / 6.75 |
| decision loss, x1000 per decision | 0.89 | 0.82 | 0.78 |
| 1-ply pick not the rollout-best | 20.2% | 20.3% | 18.9% |

By the side to move's pip count before the move (ER, then decision loss x1000):

| Pips | before | r1 | h200 |
|---|---|---|---|
| 1-30 | 14.87 / 0.53 | 11.36 / 0.83 | 11.17 / 0.49 |
| 31-60 | 15.49 / 0.68 | 10.21 / 0.54 | 9.78 / 0.54 |
| 61-90 | 10.44 / 0.89 | 8.39 / 0.78 | 7.67 / 0.76 |
| 91+ | 12.31 / 1.16 | 8.68 / 1.04 | 8.31 / 1.07 |

Both cut the ER by about a third in every pip bucket, most of it in the gammon-loss
estimate. Decision loss falls less, and the long-race pick rate does not move. r1 is
worse than the shipped net at picking moves in 1-30 pip races (0.83 vs 0.53); h200 is
not. **r1 is installed** as `models/sl_s11r3_purerace.weights.best` in `stage11r3`'s
overrides (Mark's call: h200 doubles the cost of every race evaluation, and short races
are mostly valued by the bearoff database in practice; note the benchmark's 1-30 bucket
already excludes positions the database covers). `stage11r3` differs from `stage11r`
in nets 00 and 05 only, and was the production model from 2026-12-08 until Stage 12
replaced it on 2026-12-09 (Stage 13, `stage13`, has been production since 2026-12-12). h200 stays on disk, untracked, at
`models/s11_diag/sl_purerace_h200.weights.best`.

Next: the head to head against XG 1-ply on seed 2026120501, under new cohort names.
