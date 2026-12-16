# Unrestricted whole-turn teachers

December 16, 2026 · engine `0c4b3be` · isolated `experiment/jepa-1p` worktree

**Best unlimited PR 0.935. S13 scores 1.163. The target remains below 0.5.**
The best model averages two large checker networks and calls a separate
cube network for cube decisions. The smallest successful teacher scores
0.975 using one 3.62M-parameter checker network. These are research models.
We deferred speed tests. There is no evidence of S13 speed parity and
no change to production routing, weights or model registry.

[Aggregate evidence](results.json) includes checkpoints, hashes, the active
training sample, paired intervals, official scorer results, game plans,
reference tiers and fresh-rollout estimates. Large data and weights stay in
the ignored `local/` folder. The experiment reuses the data loaders and
score conventions in [the earlier experiment](../jepa/TRANSFER.md). Neither
the JEPA loss nor any JEPA-trained weights enter these teachers.

## Main results

Lower PR is better. The December 14 unlimited benchmark contains 14,693
checker and 2,842 cube decisions in 500 games. The Paskogammon panel has
2,561 decisions. Fresh contains 4,445 decisions from 128 new game seeds
against S13 3P. Filtered is a subset of fresh. Its 3,533 decisions in 126
games exclude any parent or legal child that overlaps the earlier training
or validation arrays or the main panel, in either orientation. New active
training also excludes all fresh positions. Historical S13 overlap is unknown.

| Checker model | Cube | Main | Pasko | Fresh | Filtered |
|---|---|---:|---:|---:|---:|
| S13 | S13 | 1.163 | 2.142 | 0.934 | 1.064 |
| First phase | S13 | 1.103 | 1.906 | 0.834 | 0.925 |
| Large | S13 | 0.997 | 1.800 | 0.762 | 0.874 |
| Large | Large | 0.975 | 1.815 | 0.751 | 0.860 |
| Wide | Large | 0.996 | 1.807 | 0.701 | 0.807 |
| Large + wide | Large | 0.952 | 1.678 | 0.622 | 0.712 |
| Search update | Large | 0.982 | 1.821 | 0.733 | 0.847 |
| Replay control | Large | 0.976 | 1.823 | 0.740 | 0.850 |
| Search update + wide | Large | 0.936 | 1.693 | 0.653 | 0.753 |
| Replay control + wide | Large | **0.935** | **1.661** | 0.649 | 0.747 |
| Parent correction | Large | 1.000 | 1.818 | 0.739 | 0.846 |
| Parent student | Large | 3.071 | 5.207 | 2.864 | 3.156 |

The best main score improves by 0.228. The paired 95% interval for that
improvement is 0.166 to 0.291, based on 4,000 whole-game resamples. This
clears the requested 0.15 improvement on this panel. The interval ignores
model selection across runs and seed variation. The original large + wide
pair was stronger on fresh games. Treat these as exploratory results.
The cube model improved primary cube PR from 1.246 to 1.109 but regressed
on Pasko from 0.727 to 0.845. The wide cube model scored 1.316 on the
primary panel. Averaging the two cube models scored 1.149.

## What changed

1. [Teacher training](teacher.py) uses an independent equity head and a
   second head that shares information across moves. The large model has
   a gated 512-channel stem, five 256-channel residual blocks and two more
   blocks for comparison. The wide model uses 384 channels in the blocks
   and exponential weight averaging. The shared turn representation mixes
   mean features with a softmax-weighted mean favoring strong plays.
   The head sees that representation, the candidate's difference from it,
   and their product. It can change relative values without being told a
   candidate's rank, generation order or reference score.
2. The archived rounds contain resulting boards, offsets, cube contexts
   and searched equities. They omit the original boards and dice. The
   teacher therefore learns from sets of two to six candidate outcomes.
   At inference it embeds **every legal move**, pools the leading six by
   its own independent prediction and evaluates every move against that
   context. Averaging is over scores before selection. With the large cube
   network, independent scoring by the large checker gave 1.046, pooling
   every move gave 1.004 and pooling six gave 0.975. This comparison uses
   the same trained weights. The alternative readouts share training.
3. Two disjoint partitions of DAgger rounds 5–10 provided 7,137,867
   unlimited turns and 37,956,979 candidate rows after exclusions. Each
   phase sampled batches of 1,024 turns with replacement for 16,000 updates
   (wide 17,000). Select by loss on 14,042 reserved turns. The objective
   combines within-turn error, absolute equity error and expected regret.
   [Cube training](doubling.py) transfers the board encoder and trains
   no-double and accepted-double values and their decision margin for
   16,000 updates. Reserve 32,768 of 2,600,310 cube examples for selection.
4. [New training turns](parents.py) take existing Bellman boards, sample
   dice and cube ownership, and keep 101,938 unique parents with 2,349,230
   legal moves. The board, dice and all alternatives are retained. The
   large model and S13 disagreed on 19,494 turns. [Selection](predict.py)
   samples without replacement with higher weight on material disagreements
   and some probability on every turn.
5. [Expert iteration](improve.py) forces two or three proposed plays through
   S13 3P on 4,096 selected turns. The best queried move changed from S13
   1P on 970 of them. On 128 close decisions the two leading moves also
   received 36 live-cube common-dice trials truncated after seven half-moves.
   Reserve every fifth queried parent, leaving 3,276 training turns including
   102 paired corrections. The correction mixes half the clipped difference
   between the rollout and 3P gaps into the target. [Refinement](refine.py)
   runs 9,600 updates with 24 selected turns per 1,024-turn batch. The matched
   control uses just the ordinary replay data, with identical precision,
   optimizer, sampling seed and schedule. The tiny difference between them
   gives no evidence that this small expert round improved primary PR.
6. [Parent and dice conditioning](contextual.py) runs a shared encoder
   once, with a gated network on candidate changes including tactical
   globals. The student used 101,118 turns with teacher labels on up to
   eight moves per turn. Its accuracy makes it unsuitable for deployment.
   A separate correction trained on the selected search sample had access
   to the teacher outputs. It improved filtered PR slightly but worsened
   primary PR. The unrestricted teacher remains the better starting point.

## Validation and use

[Scoring](evaluate.py) uses move-generator order and handles double and take
decisions separately. [Independent verification](verify.py) generates legal
moves again, reconstructs features and applies a different padded inference
path before passing actual choices to the official benchmark scorer. The
standalone [player](player.py) was also run one position at a time for the
large teacher. No search, reference equity, turn identifier or stored action
table is used at play time. The interface returns rankings for unlimited
Jacoby and beavers, without calibrated outcome analytics or match support.

From this directory with the local models and Release extension available

```python
from player import Player
bot = Player(["large_1_replay", "wide_1"], cube="large_1")
# For a single checker teacher use Player(["large_1"], cube="large_1").
```

## How far from 0.5?

The replay + wide pair scored 0.90134 checker and 1.10873 cube PR. It made
40 blunders against S13's 55. Its remaining contributions to total PR are
0.063 from 3P checker references, 0.285 from truncated rollouts, 0.408 from
full rollouts and 0.180 from cube decisions. Even perfect cubes leave 0.755.
With the current cube model, checker PR must fall below 0.383. The earlier
[3P audit](../jepa/TRANSFER.md) found that S13 3P itself only reaches 0.472
by matching 8,266 of its own reference decisions exactly.

[An independent check](independent.py) froze the original 0.952 pair before
the replay control result. It uniformly sampled 96 of the 324 disagreements
with S13 among 2,927 filtered checker turns. Each proposed move got 36
full-game common-dice trials with S13 1P continuations and new seeds.
The pair gained on 57 turns, lost on 36 and tied on three. Estimated
checker PR change was −0.258 over all turns, with a 95% interval of
−0.774 to +0.288 resampling 57 source games at fixed disagreement rate.
This is imprecise, excludes initial cube decisions, depends on S13 play,
and does not give an absolute PR. These outcomes did not enter training.

The next useful step is to collect a substantially larger set of paired
live-cube gaps from new games, including decisions where all teachers
agree. Save full turns, rollout uncertainty and game provenance. Test
whether this improves learning against matched replay before compressing
the teacher. The current restricted student has too few distinct examples
and also changes architecture, so the experiment cannot isolate the cause
of its regression.

## Reproduction

From this directory use the local CUDA Python and the Release engine
built at `0c4b3be`. The neighboring experiment supplies common data
preparation and official-scoring helpers. Follow its [input setup](../jepa/REPLIES.md#reproduce)
and [panel preparation](../jepa/TRANSFER.md#reproduction). Required arrays
under `../jepa/local/` include the validation split, the two partitions
of unlimited training data, raw cube rounds, encoded cube inputs and
targets, the legal-move arrays, S13 captures, fresh games and masks.
No new JEPA model training is required when using these cached inputs.

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
python teacher.py
python evaluate.py large_0
python evaluate.py large_1
python doubling.py large_1
python evaluate.py large_1 --cube large_1
python player.py large_1
python parents.py
python predict.py large_1
python improve.py large_1
python contextual.py large_1 --student
python context_score.py large_1 student
python contextual.py large_1
python context_score.py large_1 adapt
python teacher.py --name wide --width 384 --depth 5 --seed 7826 --rate 0.68 --ema --steps 17000
python evaluate.py wide_1 --cube large_1
python evaluate.py large_1 wide_1 --cube large_1
python verify.py large_1 wide_1
python independent.py
python refine.py large_1
python evaluate.py large_1_search --cube large_1
python refine.py large_1 --control
python evaluate.py large_1_replay --cube large_1
python doubling.py wide_1
python evaluate.py large_1_search wide_1 --cube wide_1
python evaluate.py large_1 wide_1 --cube large_1+wide_1
python verify.py large_1 wide_1 --cubes large_1 wide_1
python evaluate.py large_1_search wide_1 --cube large_1+wide_1
python verify.py large_1_search wide_1 --cubes large_1 wide_1
python evaluate.py large_1_search wide_1 --cube large_1
python verify.py large_1_search wide_1
python evaluate.py large_1_replay wide_1 --cube large_1
python verify.py large_1_replay wide_1
python -m unittest discover -s . -p "test*.py"
python ledger.py
```

Use separate clean output directories when changing the sampling scheme
or checkpoints. Rollout caches resume by position within this fixed run.
GPU training can vary. The ledger checks replays against the batched scores
and assembles `local/teachers.zip` with the exact model files and hashes.
Extract the checkpoints to `local/` for use with the player.
