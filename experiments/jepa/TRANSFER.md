# Compact 1P ranking and JEPA at play time

December 16, 2026 · engine `0c4b3be` · isolated branch `experiment/jepa-1p`

Keep S13 in production. No 1P candidate reached the target below 0.5.
No timing tests were run. [Metrics, model hashes and checkpoint choices](transfer_results.json)
are separate from the ignored local training data, binaries and rollouts.
The [earlier two-evaluator blend](REPLIES.md) still has the lowest overall
number at 1.098, with more work per move.

## What the player runs

* The [paired model](NATIVE.md) is exactly the S13 architecture. Only
  parameters in the 29 ordinary-contact readouts changed. During training
  the model learned partly from a teacher that predicted a representation
  of the opponent's reply profile. The exported model has no JEPA head.
* The compact model adds a small second network to the paired evaluator.
  The best primary score came from fitting values and relative errors.
  It uses the reply teacher indirectly. There is no explicit prediction
  of a reply code at play time in this version either.
* The forecast experiment forces the second network to predict 27 numbers
  and use them with the cube state to value the move. In the JEPA arm, 26
  of those numbers approximate a learned representation of opponent replies.
  The predictor runs during play. Only training uses the target encoder,
  reconstruction and stability losses. A matched control predicts explicit
  quantities instead. All runs use the same one-ply move generator.

## Accuracy and generalization

The primary panel has 500 games, 14,693 checker plays and 2,842 cube
decisions. PR is 500 times mean loss in normalized equity. Lower is better.
Each row below was replayed through the official position scorer. Pasko
has 2,561 decisions. Fresh and filtered use 3-ply reference moves.

| Player | Checker | Cube | Primary | Pasko | Fresh | Filtered |
|---|---:|---:|---:|---:|---:|---:|
| S13 | 1.1464 | 1.2461 | 1.1626 | 2.1424 | 0.9340 | 1.0640 |
| Paired | 1.1238 | 1.1958 | 1.1354 | 2.1343 | 0.9355 | 1.0722 |
| Compact | 1.1100 | 1.1958 | 1.1239 | 2.0786 | 0.9045 | 1.0433 |
| Compact with narrow trigger | 1.1131 | 1.1958 | 1.1265 | 2.1022 | 0.9103 | 1.0506 |

The compact model changed 358 checker plays from paired, improving 185
and worsening 165. Total blunders were 52 against 55 for S13. Relative to
S13 the paired 95% interval for the compact PR change was −0.073 to −0.005.
Relative to the paired model alone it was −0.044 to +0.020. Pasko cube
PR worsened from 0.727 to 0.890 for all three alternatives.

We resampled entire games 4,000 times. These intervals omit repeated
comparisons and training variation. We used development data for training
decisions and model checkpoints. Benchmark observations informed which
ideas to pursue. Treat the results as exploratory.

[Fresh games](fresh.py) used 128 disjoint seeds 87160900 through 87161027
and produced 4,445 decisions in 4,271 positions. [The overlap audit](novel.py)
checked the parent board and every legal afterstate in both orientations.
It excluded 619 positions touching experiment training or validation arrays,
then 282 more touching the primary panel. There were 3,533 decisions in
3,370 positions across 126 games left. Historical S13 training overlap
is unknown. The filtered PR change for compact versus S13 was −0.021
with interval −0.085 to +0.051. This measures agreement with S13 3P.

## Work per move and the target

[CompactBot](compact.py) gets legal actions from the native 1P player.
It considers at most the top three within 0.070 equity of the leader,
and only changes rankings if at least two qualify and all are ordinary
contact. The adjustment is 22% of the centered difference between the
student and paired scores, bounded to ±0.035. The returned numbers are
for ranking the shortlist only. The cube action comes from paired.
The adapter assumes unlimited play with Jacoby and beavers.

The additional 510,924-byte [C++ model](compact.cpp) uses folded FP16
point embeddings, 87 existing globals, a 128-unit gated stem, a 64-unit
body with a 96-unit gated residual layer and a 48-unit gated readout.
The matrices use the S13 packed INT8 kernels. There is no reply tree.
The experimental wrapper incurs Python and feature encoding overhead.

[Trigger calibration](trigger.py) used the 98th percentile of the gap on
618 changed decisions among 9,143 eligible development turns. Skipping
the ranker above 0.010373 reduced candidate calls from 25,313 to 9,072
on the primary panel, changing 18 decisions from full compact. These
are counts only. Speed against S13 is unknown.

[Coverage audit](coverage_audit.py) uses the minimum reference loss in
each eligible set solely to bound what any such ranker could do. It
produces no moves, training examples or corrections. With paired fixed
outside the narrow trigger, even a perfect choice on all 2,242 eligible
turns scores at least **0.782** with paired cubes and **0.588** with
perfect cubes. The full ranker can change 7,541 turns. Its optimistic
bound is 0.347 with paired cubes, requiring it to recover over 80% of
the available gain for 0.5. The actual gain is about 1.5% of that gap.

[Full depth audit](audit_depth.py) found S13 3P scored 0.472 overall.
It matched its own references exactly on 8,266 decisions. It scored
0.970 on 3,363 truncated-rollout decisions and 0.848 on 5,906 full
rollout decisions. That apparent sub-0.5 result uses additional search
and a partly self-referential benchmark. It supplies no training labels.

## Training

[Student training](student.py) sampled the two disjoint DAgger partitions
from [the reply experiment](REPLIES.md), with 7,137,867 turns available
and two phases of 16,000 updates. The value student mixed 60% saved
labels with 40% from the routed teacher. An auxiliary projection onto
24 teacher coordinates and their within-turn changes showed no reliable
gain. [Quantization-aware training](polish.py) then fine-tuned the value
student for 4,800 updates. Each batch sampled 1,792 turns from 562,170
eligible ordinary turns and 256 from 28,362 eligible paired corrections.
The latter transfer cubeless differences to live play as described in
[NATIVE.md](NATIVE.md). The joint loss emphasizes the final blended
relative scores. Native INT8 PR was 1.1353 before fine-tuning, 1.1311
with a direct value loss, and 1.1239 with the joint loss. The simulated
INT8 scores differ slightly due to stem rounding and summation order.

Other probes included a permutation-equivariant three-move correction
(1.1324), changing the native FP16 point tables (1.1391 to 1.1700),
geometric single- and two-die opportunities (1.1296) and small cube
margin corrections (1.1372 to 1.1423). The geometric masks approximate
opportunities without checking full dice-use legality. The move comparison
and geometric models both exceeded 2.19 on Pasko. None was adopted.

## JEPA controls

[Training](swings.py) uses two views of a post-play board. One is the
current position. The other comprises centered cubeless equity swings
for the 21 possible opponent rolls and five outcome probabilities.
These are older evaluator estimates. The roll mean is a separate target.
The model predicts an embedding of the second view from the first,
following the representation prediction idea in [I-JEPA](https://arxiv.org/abs/2301.08243).
A decoder, variance floor and sliced distribution penalty inspired by
[VISReg](https://arxiv.org/abs/2606.02572) discourage collapse. The
controls share earlier JEPA-trained teachers, so they test only the
incremental effect of the new objective.

Each arm got 6,000 pretraining updates on 2,396,520 response examples
and two 18,000-update ranking phases with ongoing response prediction.
The ranking target mixed 45% saved labels and 55% average teacher value.
The first experiment supervised some hidden units of the final gate,
adding a 16-dimensional learned prediction to direct supervision.
The auxiliary heads are discarded. The JEPA versus direct primary
scores were 1.1362 versus 1.1622, then 1.1625 versus 1.1687 on repeat.
The intervals for the difference were −0.048 to −0.003 and −0.040 to
+0.026. On filtered games the advantage reversed on repeat.

[Game-plan probe](plan_probe.py) used 2,584 observed moves with a later
record for the same player two turns later. Five game-disjoint folds
trained class-balanced ridge classifiers on frozen features to predict
the engine's next plan label. Copying the current label had 84.3%
balanced accuracy. Using the 64 hidden units gave JEPA 72.7% versus
70.3% for direct, then 71.0% versus 71.6% on repeat. On the 398 changes
JEPA got 35.9% and 37.2% correct versus 38.7% and 39.9% for direct.
These labels are a proxy for strategy.

## Requiring the forecast during play

In the second experiment the readout sees only a prediction of the
26-dimensional response plus roll mean and cube context. Both the
PyTorch and C++ paths zero all other inputs to that gate including
before activation quantization. The JEPA version learns the target code
and the direct version predicts the 26 quantities themselves. They use
different auxiliary losses and share the same ranking teacher, data,
sampling order and inference shape. After observing that the first JEPA
codes were highly correlated, we tested an extra penalty on the target
covariance's distance from identity.

| Forecast | Primary seed 1 / 2 | Filtered seed 1 / 2 | Effective rank on development data |
|---|---:|---:|---:|
| Direct | 1.166 / 1.174 | 1.072 / 1.069 | 9.53 / 9.52 |
| JEPA | 1.173 / 1.152 | 1.062 / 1.042 | 3.78 / 3.86 |
| JEPA with covariance penalty | 1.161 / 1.146 | 1.076 / 1.104 | 8.40 / 8.82 |

Only the second covariance run had a primary interval excluding zero
against the same-seed direct control. Its filtered score went in the
other direction. These 27-dimensional codes gave only 58–60% balanced
accuracy for future plan labels. Effective rank is the exponential
of the entropy of the normalized covariance eigenvalues.

A [separate probe](forecast_probe.py) fit identical linear decoders on
18,975 Stage 12 ordinary-contact boards and tested on 18,975 others.
It excluded the experiment's response, checker, paired, validation and
reference boards in both orientations. The test measured dice-weighted
variance explained for centered roll swings. Direct forecasts achieved
44.7% and 45.2%, JEPA 13.0% and 12.7%, and JEPA with the covariance
penalty 28.5% and 29.5%. The penalty made roll information more linearly
accessible. It did not produce consistently better moves.

## Independent dice check

[Rollouts](rollout_check.py) used the frozen S13, paired, compact and
narrow players on the filtered checker turns. The 90 positions where
any two disagreed received 108 full-game trials per proposed move,
using common dice and S13 1P checker and cube decisions. All proposed
boards had to have rollout values. Agreement positions contribute zero.
The new trial outcomes were reserved for evaluation.

| Player | Checker PR change vs S13 over 2,927 turns | Game bootstrap 95% interval |
|---|---:|---:|
| Paired | −0.075 | −0.163 to −0.0006 |
| Compact | −0.101 | −0.228 to +0.029 |
| Narrow | −0.094 | −0.220 to +0.036 |

These are relative checker estimates. They exclude cube decision errors
at the original position. They depend on S13's continuation policy,
a small number of disagreements and finite trials. They cannot establish
absolute PR or a reliable benefit for compact.

The limiting training signal is the quality of the relative equity
targets. The abundant labels imitate a teacher whose decisions disagree
with rollouts, and the paired corrections come from cubeless trials.
The next useful data would be paired live-cube rollouts on independent
source games, covering a wider range of candidate gaps and reserving
whole games for validation. Keep all evaluation outcomes out of training.

## Reproduction

Start in this directory with the [native setup and models](NATIVE.md#reproduction).
Use an x64 Visual Studio developer PowerShell, the CUDA Python environment
and the same one-thread environment variables. Build and score with

```powershell
Push-Location local
cl /nologo /std:c++17 /EHsc /O2 /arch:AVX2 /fp:fast /MD /LD /I../../../cpp/include ../compact.cpp ../../../build/bgbot_lib.lib /link /OUT:compact_rank.dll
Pop-Location
python fresh.py
python novel.py
python panel.py
python contrast_data.py
python contrast.py joint direct label
python panel_score.py
python student.py latent value
python student_score.py
python stem_train.py --prepare factor full smooth
python whole_game.py stem_factor stem_full stem_smooth
python opportunity.py
python trial_score.py
python margin.py
python margin_score.py
python polish.py
python compact_score.py
python whole_game.py compact_joint --out native_replay
python trigger.py
python whole_game.py gated --out gated_replay
python swings.py jepa direct
python swings.py jepa direct --repeat
python compact_score.py --swing
python swings.py jepa direct --forecast
python swings.py jepa direct --forecast --repeat
python swings.py decorrelated --forecast
python swings.py decorrelated --forecast --repeat
python compact_score.py --forecast
python plan_probe.py
python forecast_probe.py
python audit_depth.py
python coverage_audit.py
python rollout_check.py
python transfer_summary.py
python -m unittest discover -s . -p "test*.py"
```

Use a clean output directory for new datasets or models. The fresh and
rollout scripts resume from seed- and position-indexed caches for this
fixed run. GPU reductions may change checkpoint choices. For local use
after export, the compact player is `CompactBot("joint")` from `compact.py`.
The experimental live predictor is `CompactBot("swing_forecast_jepa")`.
No production registry or model files were changed.
