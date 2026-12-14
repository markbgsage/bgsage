# Retraining net 05 (att_race) on Sage-played rollouts

Hand-off notes for training the replacement att_race net on a GPU machine. Everything
needed is in this repo: the data and its rollouts, the current weights, and the scripts.

## Why net 05

S11R2 (`stage11r`) loses to XG at 1-ply. Head to head, luck-adjusted, 100k games each,
XG 1-ply beats Sage 1P by **0.0171 ± 0.0015** points per game with the cube and
**0.0075 ± 0.0006** without it. A 3T judge of every decision where the two disagreed
explains that gap within its error, and splits it by the Sage net that made each checker
play (milli-points lost per decision, per unit cube):

| Sage net (pre-move board) | with cube | cubeless |
|---|---|---|
| **05 att_race** | **1.64 ± 0.15** | **1.35 ± 0.10** |
| 14 anch_att | 0.80 | 0.55 |
| 11 prim_anch (shared) | 0.59 | 0.44 |
| 00 purerace | 0.55 | 0.47 |
| 06 att_att | 0.64 | 0.27 |
| all nets | 0.41 | 0.33 |

Net 05 is the worst net by 2-4x, with or without the cube. The complete per-net
results, every net and the cube decisions included, are in the appendix at the end.
It is `models/sl_s9_att_race.weights.best` (byte-identical to the Stage 8 net): 400 hidden
units, trained in Stage 8 on GNUbg's 0-ply-rollout targets (the 1.8M-row contact +
crashed corpus, gpw 10 on its ~104k att_race rows). It has never seen a target that
Sage played.

One more reason the data below is shaped the way it is: in 1-ply checker play the net
that values a candidate is chosen by the **pre-move** board
(`evaluate_probs(candidate, pre_move_board)`), not by the candidate itself. Of the
positions net 05 values in Sage 1P play, only 61% are att_race positions on their own,
and 20% are **pure races** -- candidates that break contact, which net 05 values
anyway because the position before the move was still a contact one.

## The data

All files are in `data/`. Rollout rows are 26 board ints followed by the cubeless
probabilities W Gw Bw Gl Bl, post-move: the side that just moved is positive and the
opponent rolls next. That is the NN's output convention, so the rows are training
targets as they stand. VR occasionally leaves a probability at -0.0001, as in every
other rollout pile.

| File | Rows | Role |
|---|---|---|
| `s11-att-race-rollout` | 100,000 | **Round 1.** In-filter positions: for each decision in cubeless S11R2 1P self-play whose pre-move board routes to net 05, the move played plus up to two more candidates within 0.08 of it (bearoff-DB positions excluded) |
| `s11-att-race-cont-rollout` | 40,000 | **Round 2 adds these.** Continuation positions: where a side's run of net-05 decisions ends, the positions one and two half-moves later (pure races excluded) |
| `s11-att-race-benchmark-rollout` | 20,000 | **Benchmark -- never train or checkpoint on it.** In-filter positions from games on a separate seed stream; no board shared with the two sets above, in either orientation |
| `s11-att-race-general-rollout` | 96,787 | Optional guard: the GNUbg corpus rows (GNUbg targets) that S11R2 routes to net 05 on their own, i.e. the old training data's slice for this net |

Each `*-data` file (the boards alone) has a `.meta.jsonl` sidecar, one row per line:
game seed, half-move, dice, the pre-move board, the candidate's 1-ply rank and equity,
and the net the board routes to on its own. The benchmark scorer needs the
benchmark's sidecar.

How they were made (2026-12-06):

* `scripts/harvest_att_race_positions.py` (master seed 505): 30,000 self-play games
  for the training sets and 8,000 for the benchmark, S11R2 1-ply on both sides,
  no cube. About 40 seconds on 8 processes.
* `scripts/rollout_backgame_positions.py` in the parent repo: S11R2 plays every trial,
  5,184 paths, 3-ply checker play for the whole game including the second half-move
  (`--move1-full-ply`), VR on, PubEval move prefilter, no cube. All 160k positions went
  as one run (`0782e6534706`): 8,000 tasks of 20 positions on AWS Batch Spot, 512
  workers (8,192 vCPUs on 295 AMD Zen 3/4 instances, c7a/c6a/m6a), 1 h 37 min, zero
  errors, about **$210** at that day's Spot prices (the fleet ran at ~$138/h), against a
  calibrated estimate of $220-340.
* `scripts/extract_general_att_race_rows.py --data-dir <Dropbox bgsage/data>` for the
  general rows (the GNUbg corpus is git-ignored; only its extract is committed).

## Baseline: S11R2 on the new benchmark

`py -3.14 scripts/score_att_race_benchmark.py` with the shipped net, all 20,000
positions (2026-12-06):

| Measure | S11R2 |
|---|---|
| **ER, 1-ply, net from the pre-move board (the headline)** | **29.89** |
| ER, 1-ply, each board routed by itself | 24.38 |
| mean abs prob error W / Gw / Bw / Gl / Bl | 0.0098 / 0.0058 / 0.0005 / 0.0102 / 0.0031 |
| decisions with 2+ candidates in the benchmark | 5,818 |
| decision loss, x1000 per decision | 4.77 |
| 1-ply pick not the rollout-best | 29.9% |

The headline split up. Every row is net 05's valuation, because every benchmark
position's pre-move board routes to net 05; "own net" is the net the board would select
on its own (the pure-race row and own net 00 are the same 4,183 boards):

| Split | n | ER |
|---|---:|---:|
| contact | 15,817 | 27.74 |
| pure race | 4,183 | 38.00 |
| own net 05 att_race | 11,922 | 27.12 |
| own net 01 race_race | 1,311 | 29.79 |
| own net 08 att_anch | 741 | 32.54 |
| own net 21 bg_containment | 373 | 34.50 |
| own net 04 race_anch | 351 | 25.38 |
| own net 06 att_att | 344 | 25.74 |
| own net 07 att_prim | 278 | 30.02 |
| own net 12 prim_anch | 223 | 25.68 |
| own net 09 prim_race | 147 | 29.99 |
| own net 02 race_att | 91 | 22.67 |
| own net 10 prim_att | 30 | 32.46 |
| own net 11 prim_prim | 6 | 17.54 |
| 1-ply rank 1 | 9,824 | 30.48 |
| 1-ply rank 2 | 5,827 | 29.91 |
| 1-ply rank 3 | 4,349 | 28.52 |

ER here is mean |1-ply cubeless equity - rollout equity| x 1000 per position, the
same scale as the trainer's holdout ER. The headline row values every position the
way 1-ply play does (net from the pre-move board). "Decision loss" compares, within
each decision, the candidate 1-ply ranks first with the rollout-best of the
candidates the benchmark kept; since only the top 3 within 0.08 compete, it is a
lower bound on the real checker-play error.

### The pure-race candidates: a routing question as well as a training one

The 4,183 pure races (21% of the benchmark; 19,610 rows, 19.6%, of the round 1 file,
and none of the continuation file) are candidates that break contact. Net 05 values them at ER 38.0. The race net, which
values those same boards whenever they are evaluated on their own (N-ply leaves,
standalone analytics), gets **15.85** on them. Valuing them with the race net in 1-ply
play as well (`--race-by-race-net`; every other board unchanged):

| | pre-move routing (shipped) | race boards by the race net |
|---|---:|---:|
| headline ER | 29.89 | 25.25 |
| pure-race ER | 38.00 | 15.85 |
| contact ER | 27.74 | 27.74 |
| mean abs prob error W / Gl / Bl | 0.0098 / 0.0102 / 0.0031 | 0.0089 / 0.0081 / 0.0014 |
| decision loss, x1000 per decision | 4.77 | 4.02 |
| 1-ply pick not the rollout-best | 29.9% | 26.1% |
| decision loss on the 318 decisions mixing race and contact candidates | 8.67 | 2.77 |

Read the decision rows as indicative only: the benchmark keeps just the candidates that
pre-move routing ranked top 3 within 0.08, so a routing change could also promote a
candidate the benchmark never rolled out. The change itself is an engine change (1-ply
checker play in C++, under every pre-move net, not just 05) and needs its own
measurement (money and Paskogammon benchmark PR, then head to head); it is not part of
this training. It does bear on the training, though: if race candidates go to the race
net, net 05 no longer needs to learn them. The matching experiment is a round 1 trained
on a copy of `s11-att-race-rollout` with its pure-race rows dropped, scored with
`--race-by-race-net`. Until that is decided, train on the files as they are: pre-move
routing is what 1P play does today.

## Training on the GPU machine

### Setup

1. Get the repo at or after the commit that added this file (`git pull` in `bgsage`,
   or `git submodule update --remote bgsage` in a sageapp checkout). The data, the
   weights and the scripts are all tracked.
2. Build `bgbot_cpp` WITH CUDA into `build/` (MSVC + CUDA 13.1; see "Building" in
   CLAUDE.md). The trainer imports the engine from `build/`. A build older than
   2026-12-02 predates the current snake routing rule, so rebuild rather than reuse
   an old `.pyd`.
3. Python 3.14 with numpy.

The trainer is `scripts/run_s11_containment_sl.py`, the recipe used for every Stage 11
specialist: GPU SL on pre-encoded 244-input rows, 400 hidden units, 20k epochs at
alpha 3.1 then 60k at 1.0, 2,500-epoch chunks at batch 4096. After each chunk it
scores a deterministic 10% holdout (by board hash, so the same boards every run) and
keeps the best as `.best`. "Family" rows are the new data; `--extra-data` rows are a
separate "general" group; `--family-weight` oversamples the family. Output goes to
`models/s11_diag/<out-prefix>_<tag>.weights[.best]`. For scale: the snake net's 42k
rows trained in about 2.5 minutes on an RTX 4070 SUPER.

### Round 1: in-filter positions only

Warm-start from the current net, as the other Stage 11 retrains did:

```
py -3.14 scripts/run_s11_containment_sl.py --init-from models/sl_s9_att_race.weights.best --family-data s11-att-race-rollout --out-prefix sl_att_race --tag r1
```

Recommended control run, with the old data's slice as a guard against forgetting
the positions net 05 serves as an N-ply leaf. Leaves route by their own board, so
there net 05 values every att_race board, which the in-filter set covers only in
part. The containment net needed exactly this: trained on its new family rows
alone, it regressed on the ordinary positions its old data had covered.

```
py -3.14 scripts/run_s11_containment_sl.py --init-from models/sl_s9_att_race.weights.best --family-data s11-att-race-rollout --extra-data s11-att-race-general-rollout --family-weight 2 --out-prefix sl_att_race --tag r1g
```

In this run the printed `gen=` ER must not end well above its starting value (the
"initial ER" line is the shipped net's). If it rises, the net is trading its old
territory for the new.

### Round 2: add the continuation positions

Warm-start from round 1's winner and add the continuation rows to the family (the
snake net's round 2 took the same shape: its exit replies were added to the snake
rows, warm-started from round 1):

```
py -3.14 scripts/run_s11_containment_sl.py --init-from models/s11_diag/sl_att_race_r1.weights.best --family-data s11-att-race-rollout --family-data s11-att-race-cont-rollout --out-prefix sl_att_race --tag r2
```

(Add `--extra-data s11-att-race-general-rollout --family-weight 2` if the guarded run
won round 1, and start from its `.best`. Note that the holdout changes between rounds:
round 2's includes continuation rows, so compare rounds on the benchmark, not on the
trainer's ER.)

### Evaluate every candidate the same way

```
py -3.14 scripts/score_att_race_benchmark.py --att-race-weights models/s11_diag/sl_att_race_r1.weights.best --json r1.json
```

This puts the candidate in net 05's slot of S11R2, leaves the other 23 nets unchanged,
and scores the 20k held-out positions. Compare with the baseline above, row by row:

* the headline ER and the decision loss are what 1P play feels;
* the own-routing ER is what N-ply search and standalone evaluation feel;
* the pure-race and per-own-net splits show where the change came from.

A candidate that improves the headline but worsens own-routing ER is suspect: 2-ply
and deeper would get worse while 1-ply improves.

The real test is head to head against XG 1-ply, on the PC that has XG
(`logs/h2h-xg-levels/`, `run_pairing.py --cubeless`, seed 2026120501 so its games pair
with the existing S11R2 runs). Push the winning weights so that PC can run it.

### Installing a winner

1. Copy the chosen `.best` to `models/sl_s11a_att_race.weights.best` (or the next
   free name).
2. Register a model that is S11R2 with only net 05 replaced, after the `MODELS`
   dict in `python/bgsage/weights.py`:

   ```python
   MODELS["stage11a"] = {**MODELS["stage11r"],
                         "overrides": {"att_race": "sl_s11a_att_race.weights.best"}}
   ```

   (`overrides` maps a plan name to an explicit weights file; every other net keeps
   its pattern and extra-backgame file.)
3. Do NOT change `PRODUCTION_MODEL` until the head-to-head confirms the gain. The
   worker images and the app follow it.
4. Commit the weights, the registry entry, the training logs' summary and the
   benchmark JSONs, and push.

## Result: S11R3 (`stage11r3`, 2026-12-06, experimental)

S11R3 is the experimental model that collects every retrained net. It started as the net
below alone; later retrainings (net 00, `PURERACE_RETRAIN.md`) go into its `overrides`
too, so "S11R3" in the head-to-head results that follow means S11R2 with net 05 replaced.

Both rounds ran as written above, unguarded (no `--extra-data`), on an RTX 4070 SUPER:
round 1 in 10 minutes (holdout ER 29.35 -> 20.69), round 2 in 14 (holdout, which now
includes continuation rows, 26.43 -> 22.75). Round 2's net is installed as
`models/sl_s11r3_att_race.weights.best` and registered as **`stage11r3`** (S11R3): S11R2
with only net 05 replaced. `PRODUCTION_MODEL` stayed `stage11r` until S11R3 (with net 00
retrained too) was promoted on 2026-12-08. Stage 12 replaced it on 2026-12-09 and
Stage 13 (`stage13`) has been the production model since 2026-12-12.

The benchmark, all 20,000 positions (identical on the Dec 2 engine and the Sep 6 one):

| Measure | S11R2 | round 1 | round 2 = S11R3 |
|---|---:|---:|---:|
| **ER, 1-ply, net from the pre-move board** | **29.89** | **21.86** | **21.80** |
| ER, 1-ply, each board routed by itself | 24.38 | 21.37 | 21.46 |
| contact / pure race | 27.74 / 38.00 | 22.97 / 17.66 | 22.95 / 17.49 |
| mean abs prob error W / Gl / Bl | 0.0098 / 0.0102 / 0.0031 | 0.0077 / 0.0081 / 0.0009 | 0.0076 / 0.0081 / 0.0009 |
| decision loss, x1000 per decision | 4.77 | 3.81 | 3.81 |
| 1-ply pick not the rollout-best | 29.9% | 26.4% | 26.3% |

The benchmark holds in-filter positions only, so it cannot tell the rounds apart. The
trainer's holdout can (ER, each board valued by net 05 directly):

| Held-out rows | S11R2 | round 1 | round 2 |
|---|---:|---:|---:|
| continuation (4,002) | 33.09 | 41.07 | 28.53 |
| in-filter (10,196) | 29.35 | 20.69 | 20.48 |

Round 1 forgot the positions the in-filter ones turn into; round 2 recovers them and
beats S11R2 there, which is why round 2 was installed. The pure-race candidates gain
most (38.0 -> 17.5, against 15.85 for the race net on the same boards), so the
`--race-by-race-net` routing change would now buy little. Own-net slices that got worse:
12 prim_anch (223 boards) 25.68 -> 27.93, 02 race_att (91) 22.67 -> 25.06, 21
bg_containment (373) 34.50 -> 35.57. The guarded control run was not done.

Next: the head to head against XG 1-ply, cubeful and cubeless, on seed 2026120501 so the
games pair with the S11R2 runs.

## Appendix: per-net head-to-head results vs XG 1-ply (2026-12-06)

The table in "Why net 05" is the top of these. They come from the head-to-head harness
on the PC that has XG (`logs/h2h-xg-levels/`, git-ignored, so this is the record):
`h2h_net_report.py --cohort sage-1p-vs-xg-1ply-diag-20000 --cohort
sage-1p-vs-xg-1ply-cubeless-100000`. Both cohorts are S11R2 1P against XG 1-ply on seed
2026120501, so their games are paired; each has 20,000 games in which every decision
where XG chose differently from Sage was judged at 3T. "With cube" is the first 20k
games of the 100k cubeful run, replayed with transcripts; "cubeless" is the first 20k
of the 100k cubeless run (cube limit 1, Jacoby off).

On those games the judge accounts for the measured edge in both modes:

| | measured luck-adjusted Sage edge | predicted from the 3T judge | full run, 100k games |
|---|---:|---:|---:|
| with cube | -0.0140 ± 0.0034 | -0.0123 ± 0.0015 | -0.0171 ± 0.0015 |
| cubeless | -0.0071 ± 0.0013 | -0.0073 ± 0.0006 | -0.0075 ± 0.0006 |

Columns: **dec/g** is that net's decisions per game; **dis** is the share where XG's
choice differed from Sage's; **3T ppg** is the points per game XG gains on them by the
3T judge (positive = Sage loses); **mpu/dec** is milli-points lost per decision
(agreements included), per unit cube. Checker plays are attributed to the net of the
pre-move board (the net 1-ply play used to value the candidates), cube decisions to the
net of the flipped board. Slots 11, 12, 15 and 16 share one net, reported as 11.

### Checker plays

Columns 2-7 are the cubeful cohort, columns 8-13 the cubeless one.

| Net | dec/g | dis | 3T ppg | ± SE | mpu/dec | ± SE | dec/g | dis | 3T ppg | ± SE | mpu/dec | ± SE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **05 att_race** | **0.90** | **21.3%** | **+0.0026** | **0.0003** | **+1.64** | **0.15** | **1.14** | **22.2%** | **+0.0015** | **0.0001** | **+1.35** | **0.10** |
| 00 purerace | 1.43 | 31.9% | +0.0018 | 0.0002 | +0.55 | 0.06 | 2.22 | 30.9% | +0.0010 | 0.0001 | +0.47 | 0.04 |
| 14 anch_att | 1.74 | 16.6% | +0.0017 | 0.0003 | +0.80 | 0.12 | 1.92 | 16.0% | +0.0011 | 0.0001 | +0.55 | 0.07 |
| 11 prim_anch (shared x4) | 1.69 | 20.6% | +0.0014 | 0.0003 | +0.59 | 0.09 | 1.98 | 19.2% | +0.0009 | 0.0001 | +0.44 | 0.07 |
| 06 att_att | 1.42 | 12.4% | +0.0012 | 0.0002 | +0.64 | 0.09 | 1.55 | 11.1% | +0.0004 | 0.0001 | +0.27 | 0.07 |
| 01 race_race | 1.03 | 30.5% | +0.0008 | 0.0004 | +0.28 | 0.19 | 1.27 | 28.3% | +0.0010 | 0.0002 | +0.77 | 0.12 |
| 13 anch_race | 0.98 | 37.2% | +0.0009 | 0.0003 | +0.56 | 0.17 | 1.30 | 36.8% | +0.0007 | 0.0002 | +0.55 | 0.12 |
| 10 prim_att | 1.20 | 14.2% | +0.0009 | 0.0005 | +0.61 | 0.16 | 1.34 | 14.8% | +0.0004 | 0.0001 | +0.31 | 0.10 |
| 07 att_prim | 1.03 | 13.3% | +0.0009 | 0.0003 | +0.50 | 0.15 | 1.21 | 13.8% | +0.0007 | 0.0001 | +0.61 | 0.11 |
| 02 race_att | 0.79 | 18.0% | +0.0006 | 0.0003 | +0.59 | 0.17 | 1.00 | 16.0% | +0.0002 | 0.0001 | +0.22 | 0.11 |
| 04 race_anch | 0.97 | 13.2% | +0.0003 | 0.0003 | +0.14 | 0.12 | 1.38 | 13.1% | +0.0003 | 0.0001 | +0.23 | 0.09 |
| 03 race_prim | 0.27 | 15.5% | +0.0002 | 0.0002 | +0.59 | 0.30 | 0.34 | 15.6% | +0.0001 | 0.0001 | +0.36 | 0.19 |
| 20 bg_p3 | 0.13 | 20.2% | +0.0002 | 0.0002 | +1.18 | 0.58 | 0.14 | 20.0% | +0.0002 | 0.0001 | +1.41 | 0.48 |
| 08 att_anch | 1.28 | 19.4% | -0.0000 | 0.0003 | -0.02 | 0.12 | 1.70 | 20.3% | +0.0002 | 0.0002 | +0.11 | 0.10 |
| 18 bg_middle | 0.19 | 25.4% | +0.0001 | 0.0002 | +0.14 | 0.40 | 0.21 | 23.7% | -0.0001 | 0.0001 | -0.31 | 0.33 |
| 19 bg_double | 0.16 | 28.3% | -0.0003 | 0.0001 | -0.92 | 0.47 | 0.17 | 27.0% | +0.0001 | 0.0001 | +0.33 | 0.39 |
| bearoff DB | 1.09 | 5.1% | +0.0000 | 0.0000 | +0.00 | 0.00 | 1.76 | 5.6% | +0.0000 | 0.0000 | +0.00 | 0.00 |
| 17 bg_deep | 0.16 | 26.2% | -0.0003 | 0.0001 | -0.86 | 0.39 | 0.18 | 28.0% | -0.0000 | 0.0001 | -0.01 | 0.35 |
| 23 bg_massive | 0.08 | 29.5% | -0.0002 | 0.0001 | -1.54 | 0.57 | 0.08 | 30.7% | -0.0002 | 0.0001 | -2.14 | 0.61 |
| 09 prim_race | 0.46 | 20.8% | -0.0013 | 0.0003 | -0.56 | 0.28 | 0.65 | 23.3% | -0.0004 | 0.0001 | -0.61 | 0.18 |
| 21 bg_containment | 0.25 | 27.2% | -0.0019 | 0.0007 | -2.92 | 0.75 | 0.43 | 27.2% | -0.0010 | 0.0002 | -2.31 | 0.47 |
| **total** | 17.27 | 19.8% | +0.0098 | 0.0014 | +0.41 | 0.04 | 21.98 | 19.6% | +0.0073 | 0.0006 | +0.33 | 0.03 |

### Cube decisions, by net (cubeful cohort)

| Net | dec/g | dis | 3T ppg | ± SE | mpu/dec | ± SE |
|---|---:|---:|---:|---:|---:|---:|
| bearoff DB | 0.77 | 1.6% | +0.0007 | 0.0002 | +0.35 | 0.10 |
| 14 anch_att | 0.70 | 3.0% | +0.0006 | 0.0001 | +0.80 | 0.10 |
| 07 att_prim | 1.32 | 1.2% | +0.0005 | 0.0002 | +0.36 | 0.06 |
| 06 att_att | 1.42 | 0.8% | +0.0004 | 0.0001 | +0.28 | 0.04 |
| 10 prim_att | 0.91 | 1.7% | +0.0003 | 0.0001 | +0.33 | 0.08 |
| 20 bg_p3 | 0.11 | 3.8% | +0.0002 | 0.0001 | +1.58 | 0.43 |
| 02 race_att | 0.86 | 1.2% | +0.0002 | 0.0001 | +0.08 | 0.06 |
| 19 bg_double | 0.12 | 3.7% | +0.0001 | 0.0001 | +0.67 | 0.38 |
| 13 anch_race | 0.24 | 3.0% | +0.0001 | 0.0001 | +0.26 | 0.16 |
| 17 bg_deep | 0.10 | 1.0% | +0.0000 | 0.0000 | +0.42 | 0.15 |
| 05 att_race | 0.60 | 0.2% | +0.0000 | 0.0000 | +0.06 | 0.04 |
| 11 prim_anch (shared x4) | 0.82 | 1.0% | +0.0000 | 0.0001 | +0.07 | 0.06 |
| 23 bg_massive | 0.05 | 3.4% | +0.0000 | 0.0000 | +0.81 | 0.48 |
| 08 att_anch | 2.34 | 0.1% | +0.0000 | 0.0001 | +0.01 | 0.02 |
| 04 race_anch | 1.29 | 0.1% | +0.0000 | 0.0001 | +0.01 | 0.02 |
| 18 bg_middle | 0.14 | 3.4% | +0.0000 | 0.0001 | +0.72 | 0.36 |
| 03 race_prim | 0.30 | 3.4% | +0.0000 | 0.0001 | +0.27 | 0.19 |
| 00 purerace | 0.98 | 0.4% | -0.0000 | 0.0001 | -0.05 | 0.02 |
| 21 bg_containment | 0.28 | 1.5% | -0.0001 | 0.0002 | -0.02 | 0.25 |
| 09 prim_race | 0.32 | 0.3% | -0.0002 | 0.0002 | -0.09 | 0.18 |
| 01 race_race | 0.79 | 1.1% | -0.0003 | 0.0001 | -0.24 | 0.09 |
| **total** | 14.47 | 1.1% | +0.0025 | 0.0006 | +0.17 | 0.02 |

### Cube decisions, by kind (cubeful cohort)

| Cube decision | dec/g | dis | 3T ppg | ± SE | mpu/dec | ± SE |
|---|---:|---:|---:|---:|---:|---:|
| double: XG no | 13.11 | 0.7% | +0.0025 | 0.0003 | +0.22 | 0.01 |
| take: XG no | 0.19 | 7.7% | +0.0008 | 0.0002 | +2.30 | 0.42 |
| double: XG yes | 0.68 | 5.8% | -0.0004 | 0.0004 | -0.57 | 0.21 |
| take: XG yes | 0.48 | 2.4% | -0.0005 | 0.0002 | -0.74 | 0.19 |
| **total** | 14.47 | 1.1% | +0.0025 | 0.0006 | +0.17 | 0.02 |

Most of the cube gap is XG holding where Sage 1P doubles (centred cube, contact, or a
race within 15 pips): Sage's 1-ply over-doubling.
