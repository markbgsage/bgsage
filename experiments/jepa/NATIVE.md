# Paired rollout corrections in the native 1P engine

2026-12-16 · engine `0c4b3be` · isolated branch `experiment/jepa-1p`

**Keep S13 in production.** The best native experiment scores **1.1354**
against S13's **1.1626** on the December 14 unlimited panel. The target is
below 0.5. A second sampling seed scored 1.1449. Speed remains unmeasured
while another calculation uses the CPU.

The candidate is `local/native_paired.dcfn`. It uses S13's existing 1P
implementation, routing, FP16 stems, packed INT8 matrices, layer dimensions
and cube branches. Only the floating-point parameters of 29 ordinary contact
readouts change. There is no teacher, search, extra board feature, reranker
or new inference code at runtime. The file is 22,881,224 bytes, like S13.
This preserves the computation per board. It cannot establish wall-clock
parity. No production file or registry entry changed.

## Accuracy

The [results file](native_results.json) includes hashes, selected checkpoints,
paired intervals, blunders and secondary scores. The main panel contains
14,693 checker plays and 2,842 cube decisions. PR is 500 times mean reference
equity loss. Lower is better. Each row was scored through the native engine
and official scorer. The last column covers 2,561 Paskogammon decisions.

| Training variant | Checker | Cube | Unlimited | 95% interval for change vs S13 | Paskogammon |
|---|---:|---:|---:|---:|---:|
| S13 | 1.1464 | 1.2461 | 1.1626 | | 2.1424 |
| Saved labels | 1.1525 | 1.2418 | 1.1670 | −0.0141 to +0.0236 | 2.1527 |
| Reply teacher | 1.1481 | 1.2275 | 1.1610 | −0.0208 to +0.0178 | 2.1458 |
| Reply plus INT8 weight updates | 1.1394 | 1.2547 | 1.1581 | −0.0276 to +0.0175 | 2.1972 |
| Close moves, no rollout correction | 1.1460 | 1.2226 | 1.1584 | −0.0207 to +0.0125 | 2.1481 |
| **Close moves plus paired rollouts** | **1.1238** | **1.1958** | **1.1354** | **−0.0469 to −0.0074** | **2.1343** |
| Paired plus INT8 weight updates | 1.1243 | 1.2560 | 1.1456 | −0.0399 to +0.0048 | 2.1814 |
| Paired, new minibatch seed | 1.1345 | 1.1987 | 1.1449 | −0.0373 to +0.0027 | 2.1214 |
| Paired, no teacher | 1.1340 | 1.2272 | 1.1491 | −0.0323 to +0.0061 | 2.1405 |
| Paired, half of each batch | 1.1281 | 1.2113 | 1.1416 | −0.0415 to −0.0008 | 2.1513 |

The selected paired model improved 100 positions and worsened 77. Blunders
fell from 55 to 54. Its Paskogammon cube PR worsened from 0.7271 to 0.8902
even though overall PR improved slightly. The secondary overall interval
includes zero. A fresh process loading the paired file first reproduced the
full primary score. Match play, rollout quality and outcome analytics remain
untested. The 78-class outcome weights are frozen but consume altered inputs.

Intervals use 4,000 bootstrap resamples of positions, keeping the two cube
decisions together. They cover within-panel variability. The benchmark has
been consulted across experiments. No multiple-comparison correction, game
clustering or seed uncertainty is included. The repeat shares the training
set and teachers. Its interval includes zero. Winning this comparison says
little about a JEPA-specific effect or head-to-head strength.

## What changed in training

* [freeze.cpp](freeze.cpp) captures quantized inputs immediately before the
  board readout, including per-row scale, phase and routed specialist. Training
  uses [a differentiable copy](native_heads.py) of the gate and expert mixture.
  Grouping by specialist permits batched GPU training. Native export edits a
  copy of the checksum-pinned S13 file. Race, deep checker, deep cube,
  cubeless columns and all earlier layers remain byte-identical. Only the
  two INT8 variants also adapt the quantized board readout matrix using
  straight-through rounding.
* Reuse the [previous six rounds](REPLIES.md) with benchmark and validation
  board exclusions in both orientations. Sample 140,000 turns per round,
  840,000 in total with 4,427,712 candidate rows. Draw 600,000 Bellman
  cube examples, retain 569,228 with maximum encoded remaining cube depth,
  and set aside the first 32,768 of those for model selection. This treats
  maximum depth as uncapped. The encoding also saturates at four remaining
  doublings. The cube teacher saw the parent corpus, so this split is an
  optimization check only. The reply teachers supply 45% of the ordinary
  targets, using the routed checker and the single-head cube network.
* [paired_data.py](paired_data.py) uses Stage 12 Gen-2 common-random-number
  rollouts, 72 paths truncated at depth seven. After rejecting 435 turns
  touching reference or validation boards, 33,565 turns with 103,463
  finalists remain. The rollouts are cubeless. Subtract S13's dead-cube
  estimate, center the residual within each turn and clip at ±0.04. Add
  it to S13's live centered-cube value. This assumes relative checker errors
  transfer between cube states. It does not measure live-cube rollout equity.
* [native_train.py](native_train.py) emphasizes moves close to the best
  under either S13 or the target. Fit relative changes, limit the requested
  correction, penalize large absolute shifts and train on cube decision
  margins jointly. Each update samples 1,024 turns and 1,024 cube boards.
  Paired models replace a quarter of the turns with rollout examples,
  except for the half-batch control. Sampling seeds are 817 and 1563.
  Run 3,600 updates after warmup. Select once per 360 steps by validation
  checker loss plus 0.25 times cube loss. The winner used step 3,240.
  On 14,042 restricted validation turns its raw checker regret was 0.943
  versus 0.932 at initialization. Native scoring includes all legal plays,
  terminal handling and structural bounds. The training proxy omits these
  engine overrides. Validation loss alone is a weak guide to actual PR.

## What blocks 0.5

The paired checker's errors alone contribute 0.942 overall PR. With its cube
decisions fixed, reaching 0.5 requires removing over 67% of checker error.
[Diagnostic analysis](native_gap.py) uses reference answers to find limits
for specific sets of moves. A perfect choice among the top selections of S13,
paired, the two earlier reply models and their two blends still costs 0.573
overall PR with perfect cubes. Perfect choice between S13's first two moves
costs 0.205, and among its first three costs 0.088. These are unattainable
oracle scores. They show why new ranking information matters.

A separate [two-move probe](duel.py) tested this idea. It uses point counts,
bar, off, cube owner and mean equity to predict an antisymmetric correction
bounded by 0.04. Only two close ordinary contact finalists are eligible.
The validation loss selected step 1,500. [Offline replay](duel_score.py)
with cached S13 scores changed 317 picks, improving 151, worsening 156 and
tying 10. Unlimited PR was 1.1628, so this probe stays out of the native
candidate. Highest priority for further training is paired **live-cube**
labels on close attacking and priming alternatives with held-out source
games. The current data cannot establish game-level independence.

## Reproduction

Start with the [reply experiment setup](REPLIES.md#reproduce) and the local
S13 Release extension and static library built from this checkout. Copy
`crn_2t_*.npy` from the same Stage 12 Gen-2 corpus as `sib_boards.npy` into
the ignored `local` folder. From this directory in an x64 Visual Studio
developer PowerShell with the CUDA Python environment active, run

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
Push-Location local
cl /nologo /std:c++17 /EHsc /O2 /arch:AVX2 /fp:fast /MD /LD /I../../../cpp/include ../freeze.cpp ../../../build/bgbot_lib.lib /link /OUT:freeze.dll
Pop-Location
python freeze_data.py
python paired_data.py
python native_train.py reply labels int8
python native_score.py reply labels int8
python native_train.py close paired paired_int8
python native_score.py close paired paired_int8 --out paired_scores
python native_train.py paired_repeat paired_labels paired_half
python native_score.py paired_repeat paired_labels paired_half --out repeat_scores
python native_gap.py
python duel.py
python duel_score.py
python -m unittest discover -s . -p "test*.py"
```

The capture helper uses MSVC and Windows. GPU reductions may differ between
runs. For experimental 1P use from this directory with the engine on the
Python path, load the single file directly

```python
from bgsage import DirectCubefulAnalyzer
bot = DirectCubefulAnalyzer(dcfn_path="local/native_paired.dcfn",
                           eval_level="1ply", parallel_threads=1)
```
