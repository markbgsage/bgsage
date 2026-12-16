# Predicting opponent reply profiles at one ply

2026-12-16, engine `0c4b3be`, branch `experiment/jepa-1p`. The requested
unlimited PR below 0.5 remains open. Keep S13 in production. The best measured
PR is 1.098 using two evaluators. There is no speed result. See
[raw metrics, checkpoint choices and hashes](reply_results.json).

## Full unlimited benchmark

All 17,535 decisions in the December 14 reference, including 14,693 checker,
2,189 double and 653 take decisions. Lower is better. Delta is relative to S13.
All candidates use static inference without reply generation or search.

| Method | Checker | Cube | Overall | Delta | Paired 95% interval for delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| S13 | 1.146 | 1.246 | 1.163 | | |
| Single head | 1.155 | 1.191 | 1.160 | −0.002 | −0.071 to +0.065 |
| Eight learned heads | 1.131 | 1.191 | 1.140 | −0.022 | −0.091 to +0.044 |
| S13 on pure race turns, eight heads on contact, new cube | 1.103 | 1.191 | 1.117 | −0.045 | −0.114 to +0.020 |
| S13 and single head, 80/20 | 1.077 | 1.208 | **1.098** | −0.064 | −0.093 to −0.038 |
| S13 and eight heads, 80/20 | 1.084 | 1.208 | 1.104 | −0.059 | −0.086 to −0.033 |

The 80/20 weights were fixed before scoring the first blend. Both checker
and cube values are blended before choosing an action. In the best blend, 342
checker picks changed, 185 improved and 111 worsened, with the remainder
tied on reference equity. Checker blunders fell from 35 to 31. The race
switch is exploratory, motivated by the observed race deficit. It invokes
exactly one evaluator per decision, selected on the pre-roll board.

Intervals resample the 16,889 benchmark positions 4,000 times, keeping the
two cube decisions together. They describe sampling variability within
this panel. They omit dependence between positions in the same game,
repeated benchmark comparisons and training seed variation. The single
model's apparent edge includes zero. Replication on fresh games is needed.
The references include S13-played rollouts and shallower evaluations.

## Why 0.5 is still distant

Even with perfect cube decisions, the best blend's checker errors alone
contribute 0.902 PR. For S13 those contributions are 0.105 from 3P,
0.368 from 3T and 0.487 from full rollout references. The best checker
blend reduces them to 0.083, 0.348 and 0.471.

An **unattainable diagnostic** picks whichever of S13 and the eight-head
network chose the better move using the answer key. This still incurs
0.736 checker PR or 0.617 overall with perfect cube play. Choosing between
their top moves cannot reach the target. No such answer-key choice is used
by the bots. The next useful target is the ranking of moves both models miss.

A separate label-quality check sampled 1,200 positions (1,243 decisions,
seed 4220) uniformly without replacement. S13 1P scored 1.096 and S13 3P
0.557, with a position bootstrap interval of 0.381–0.745 for 3P.
This small diagnostic did not establish sub-0.5 accuracy for a potential
teacher. It did not supply training labels. Prioritize independent, paired
higher-quality rollout labels on *new* close decisions before scaling
the same objective further. Keep those games separate from evaluation.

## Training and controls

1. Start with the [first experiment's](README.md) validation split and
   benchmark exclusions in both orientations. Use 2,396,520 post-play
   examples from the existing Stage 12 Gen-2 base and sibling corpora.
   Each has 21 cubeless equity estimates by possible opponent roll and
   five probabilities. The estimates come from the older evaluator, with
   some means calibrated to rollout data. They are not 21 independent
   full rollouts. See [corpus builder](../nn_arch/build_gen2_sibling_corpus.py).
2. A gated 256-unit stem and three residual blocks produce a 128-dimensional
   board code. Both arms predict the 21 mean-centered swings and five
   probability targets. Doubles have weight 1/36, others 2/36. JEPA adds
   prediction of a learned 32-dimensional embedding of the whole response
   vector, reconstruction to retain information, and a VISReg-inspired
   scale and sliced-distribution penalty. Both sides learn. This is
   cross-view training on a reply distribution, not a multi-turn trajectory.
   Remove training-only heads and condition the value readout on cube context.
3. Pretrain for 8,000 batches of 4,096, then train on 3,530,681 unlimited
   Jacoby turns from DAgger rounds 5–10 for 20,000 batches of 1,536.
   Select by 500 times mean regret on 14,042 held-out unlimited turns.
   On the full benchmark the first reply JEPA model scored 1.274 and
   the matched direct-regression control 1.243 with separately transferred
   cube networks. With S13 cube and 80/20 checker blends they scored
   1.117 and 1.119. This does not establish a JEPA-specific gain.
   [Replay](replay.py) independently verified 1.117 through the official
   position scorer and obtained 1.110 when also blending initial cube values.
4. From the JEPA checkpoint continue two variants on the remaining
   3,607,186 eligible turns for 18,000 updates. Across phases, 7,137,867
   turns and 37,956,979 candidate rows were available. Sampling with
   replacement does not guarantee visiting every row. The eight-head
   variant adds a learned softmax over eight residual values based on board
   and cube state, initialized to preserve the original predictions. All
   heads run for each position. The fixed single-head control keeps training
   without routing. Validation chose step 18,000 for the routed model and
   14,000 for the control. Only the JEPA branch received this extension.
5. Transfer the extended single-head network to both cube outputs using
   2,600,310 eligible unlimited examples for 16,000 batches of 4,096.
   Both extended variants share this new cube network. Final scores use
   batched GPU inference, legal move generation order and native S13
   scores checked against the official reference scorer. No speed tests.

## Reproduce

Use the [original setup](README.md#reproduction), including the original
validation set and benchmark arrays. In the ignored local directory supply
the checker and cube files for rounds 5 through 10 using the same naming
as rounds 7 and 10. Add `base_boards.npy`, `base_probs.npy`, `base_roll21.npy`
and the three corresponding `sib_` files. Commands from this directory:

```powershell
python reply_data.py
python reply_train.py pretrain
python reply_train.py tune
python reply_score.py --baseline
python reply_score.py
python cube.py --tag reply
python score.py --tag reply
python replay.py jepa
python reply_data.py --remainder
python reply_train.py extend
python reply_score.py --extend
python cube_data.py --unlimited
python cube.py --tag reply --unlimited
python final_score.py
python teacher_probe.py
python test_jepa.py
```

Use `Bot("routed", "reply")` for the standalone model, `UnlimitedPhase()`
for the race switch or `UnlimitedBlend("plain")` for the best blend from
[engine.py](engine.py). These models target unlimited play only. The local
weights and prepared arrays stay outside version control.
