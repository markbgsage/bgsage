# JEPA for one-ply checker and cube decisions

**Transfer experiments** — [Compact rankers and live reply forecasts](TRANSFER.md)
cover the 1.124 PR model, the separate 1.127 reduced-work variant, two-seed
JEPA controls, game-plan prediction and tests on new games.

**Native 1P follow-up** — [Paired rollout corrections](NATIVE.md) reached
1.135 unlimited PR in one S13-format model. No timing tests yet.

**Follow-up** — [Opponent reply profiles and expanded unlimited training](REPLIES.md)
improved standalone unlimited PR to 1.140 and the two-model result to 1.098.
The results below cover the initial sibling experiment.

Experiment on engine `0c4b3be`, 2026-12-16. No changes to production code, weights or routing.
The research bot in [engine.py](engine.py) makes a single evaluation of each legal
post-play board and a single evaluation of a legal cube offer position. It uses
the existing move generator, board encoding and match equity table. It has no
rollout, probability, beaver-action or multi-ply interface. It predicts double
and take decisions under the conventions of the PR benchmarks.

## Decision and benchmark PR

**Keep S13.** This compact JEPA model missed the PR target in all three
suites. No speed result is available. Each experimental arm below uses its
own checker and cube networks. Lower PR is better.

| Suite | Decisions | S13 | Supervised | JEPA | S13 checker / cube | JEPA checker / cube |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unlimited | 17,535 | 1.163 | 1.974 | 1.991 | 1.146 / 1.246 | 1.991 / 1.987 |
| Five-point match | 18,292 | 1.158 | 2.029 | 1.977 | 1.155 / 1.184 | 2.001 / 1.801 |
| Paskogammon | 2,561 | 2.142 | 3.222 | 3.025 | 2.350 / 0.727 | 3.054 / 2.829 |
| Decision-weighted | 38,388 | 1.226 | 2.083 | 2.053 | | |

One training seed, 1216. The differences versus the control vary by suite.
JEPA made 106, 107 and 27 checker blunders (equity loss above .08) versus
35, 32 and 17 for S13. Even with S13 making all cube decisions the JEPA
checker scored combined PR of 1.871, 1.904 and 2.756. The checker gap
alone rules out replacing S13 with this model.

Across 33,044 checker decisions, PR was 2.112 for the supervised control,
2.094 with spread and inverse losses, and 2.068 with the full JEPA objective.
Removing prediction alone improved unlimited checker PR to 1.966 while
worsening match and Paskogammon to 2.063 and 3.166. On the smaller validation
candidate sets, the supervised scorer won (2.041 vs 2.076 JEPA). The modest
pooled edge is inconclusive with one seed. [Results and hashes](results.json)
include checker PR by game plan, with each pair giving count and PR.

### What did the representation retain?

A class-balanced ridge classifier read five existing engine game-plan labels
from the frozen representations. It trained on the first stored candidate
from each of 60,000 sampled training turns and was evaluated on the first
candidate from each of 20,000 held-out turns. Balanced accuracy averages
recall over pure race, racing, attacking, priming and anchoring.

| Features | Mover | Opponent | Mover priming recall |
| --- | ---: | ---: | ---: |
| Original 320 inputs | 83.7% | 83.9% | 68.1% |
| Supervised 64 | 77.7% | 73.9% | 59.0% |
| JEPA 64 | 79.2% | 75.3% | 66.3% |

JEPA retained somewhat more plan information than the supervised bottleneck.
The original inputs performed best. Even the improved priming recall left
JEPA at 2.510 checker PR on unlimited priming positions versus 1.434 for S13.
The probe detects existing structural labels and gives no evidence of planning
across future turns. Effective rank (exponential entropy of covariance
eigenvalues) rose from 4.44 to 9.55 out of 64. The minimum coordinate
standard deviation was 1.00 for JEPA. These measures rule out complete
collapse but show substantial redundancy.

The next useful test is whether predicting a *future* game plan across
opponent replies helps tactical ranking. That needs linked trajectories or
reply distributions. Compare against a supervised control at the same
training scale and a routed baseline. Expanding only this sibling objective
has weak support from the current data.

## Why these targets

The [original JEPA idea](https://arxiv.org/abs/2301.08243) predicts representations
of related views. For backgammon, enforcing identical representations of all plays
of a roll would hide a blunder. Here each pair consists of two different legal
afterstates from the same turn. Given the first embedding and the change in
the 196 checker features, predict the second embedding. Both sides receive
gradients. This learns the effect of a board edit conditional on strategic
context. The corpus lacks trajectories for these candidate sets. It cannot
show whether the network can anticipate the opponent's plan several rolls ahead.

* [LeJEPA](https://arxiv.org/abs/2511.08544) uses random projections and
  characteristic functions to discourage collapse without a moving teacher.
  [VISReg](https://arxiv.org/abs/2606.02572) separates scale control and
  distribution matching. We adapted the latter because sibling positions are
  closely related and some game plans are rare. We penalize standard deviations
  below one and compare the sorted values of 32 random projections of
  standardized embeddings to normal quantiles. This is an adaptation to the
  scorer. The vision experiments use different tasks and data.
* [PolarReg](https://arxiv.org/abs/2611.31216) questions full isotropy and
  separates directional and radial constraints. We monitored effective rank
  as well as per-coordinate scale. We did not implement PolarReg or assume
  uniform variance implies useful strategy.
* [Toso et al.](https://arxiv.org/abs/2610.07540) show why predictive training
  with broad latent dispersion can still lose controllable changes. We add an
  inverse linear readout of checker edits from embedding differences. Its
  target is the board difference, not dice or an action sequence.

## Model and controls

The v4 encoder supplies 297 board features and 23 cube and score features in
the next roller's perspective. A 320 to 256 linear stem with a multiplicative
SiLU gate yields 128 channels. A residual layer feeds a 64-dimensional
strategy representation, followed by a 64-unit readout predicting the mover's
cubeful equity. There is no hard game-plan router. Training uses within-turn
centered Huber error, a smaller absolute loss, and soft expected equity regret.
The JEPA term adds 0.004 times the sum of prediction loss, spread loss, and
three times inverse loss. The predictor and inverse head disappear at inference.
The supervised control uses the same scorer, initialization and minibatch
sequence. An additional checker ablation keeps spread and inverse losses only.

Checker training samples 2,048 turns with replacement per update for 10,000
updates after four warmups. Checkpoints minimize 500 times mean decision
regret on 20,000 held-out turns, evaluated every 1,000 updates. This is
restricted to the two to six supplied candidates per turn. The benchmark
includes every legal candidate. A separate copy of each selected scorer is
fine-tuned for 6,000 updates of 4,096 cube examples after four warmups.
Its two outputs estimate no-double and double/take at root stakes, with a loss
on the doubling margin. The match conversion uses the engine MET. Training
handles uncapped negative beavers and approximates capped positions by the
ordinary take value. No benchmark score selects a checkpoint.

## Data separation

Two local DAgger rounds, 7 and 10, provide 3P checker and Bellman labels.
The split samples 810,000 turns per round, holding out 10,000 each. We filter
entire turns against a union of 2,226,151 board keys in both orientations from
the three benchmarks below and the local backgame JSONL suites, including
candidate boards. We also exclude training examples touching validation
boards. A conservative 64-bit hash collision can exclude extra rows.
Validation retained all 20,000 turns. Training retained 1,598,680 turns
(8,862,504 boards) after 1,320 exclusions. The cube pass kept 1,340,089
eligible examples after 1,514 exclusions. This is board-level separation.
Source games cannot be reconstructed from these shards. S13 had substantially
more training data, model capacity, specialization and distillation.

The comparison uses the 2026-12-14 references, which mix 3P, 3T and S13-played
rollouts. PR is 500 times mean reference equity lost per scored decision.
The scorer generates legal boards independently, checks equality with
the reference board set and breaks ties by generator order. Cube offers
and responses are counted separately using the benchmark flags. These
scores measure reference agreement. They do not establish head-to-head
strength or true equity.

## Reproduction

Run from the engine worktree with a matching MSVC Release extension in
`build/`, CPython 3.14, NumPy and CUDA PyTorch 2.10.0+cu130. Set OMP, MKL and
OpenBLAS thread counts to one. The experiment keeps local data and weights
in ignored `experiments/jepa/local/`. Place the two rounds' `sibling_3p_turns.npz`
there as `round7.npz`, `round10.npz`, and their `bellman_3p.npz` as `cube7.npz`,
`cube10.npz`. Use a fresh directory for a different corpus or reference set.

```powershell
Set-Location experiments/jepa
python prepare.py
python score.py --prepare
python train.py
python cube_data.py
python cube.py
python score.py
python probe.py
python train.py --arms inverse
python score.py --s13-cube --arms jepa control inverse
python test_jepa.py
```

For a single position, from that directory with one CPU thread configured:

```python
from engine import Bot
from bgsage import STARTING_BOARD
bot = Bot()
print(bot.checker_play(list(STARTING_BOARD), 6, 1)[0])
print(bot.cube_action(list(STARTING_BOARD)))
```

Six focused tests passed, including a live check of the standalone bot
with both unlimited and match contexts. Benchmark scoring used batched
PyTorch inference for the prototypes and native 1P for S13.
No speed measurements were taken during the unrelated CPU calculation.
A later comparison needs identical positions, output scope, move generation,
encoding and thread budgets on an idle machine. The PyTorch research adapter
has no optimized native kernel. Parameter count alone cannot establish speed.
