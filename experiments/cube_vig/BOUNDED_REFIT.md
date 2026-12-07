# Cube vig after bounding S11 probabilities

The probability fix changes the conclusion about pure races. On 698 held-out race turns the branch neural network now scores **0.01099** vig RMSE against **0.01504** for Janowski. The overall model choice stays the same. Validation again selected the 16-unit branch network after five epochs. It scores **0.02147** on the full benchmark, 27.3% lower than the current Janowski engine and 11.6% lower than the current S11 ridge option. [Full scores and paired comparisons](artifacts/cube_vig_population_bounded_refresh/scores.json)

## Benchmark and validation

The three original draws comprise 10,000 training, 2,000 validation, and 4,000 benchmark pre-roll positions from disjoint S11R2 unlimited games. Each eligible turn has equal weight within its split, including natural repeats and turns on which the opponent owns the cube. We kept the draws and policy settings fixed to isolate the engine correction. The sampled game histories still come from the original self-play policy. We reran both cubeful and genuinely cubeless full-game rollouts on the corrected engine using the original dice seeds. Each distinct state received four paired batches of 144 trials per policy. We pooled the no-double and double/take branches before choosing the optimal cube action and subtracting the cubeless rollout equity. [Sampling design](LARGE_POPULATION.md#sampling-design) · [Fresh training data](artifacts/cube_vig_population_bounded_refresh/train/train.jsonl.gz) · [Validation data](artifacts/cube_vig_population_bounded_refresh/validation/validation.jsonl.gz) · [Benchmark data](artifacts/cube_vig_population_bounded_refresh/test/benchmark.jsonl.gz)

Each family used its original hyperparameter grid and training procedure. Validation selected the configuration within each family and the overall winner before the refreshed benchmark was scored. Every model had the same exact-settlement rule. The historical scores below use the original engine and labels. The other columns use the corrected features and fresh rollout targets. [Historical benchmark](LARGE_POPULATION.md) · [Refit plan](artifacts/cube_vig_population_bounded_refresh/refit_plan.json) · [Selected configurations](artifacts/cube_vig_population_bounded_refresh/models/lock.json)

| Model | Historical benchmark | New validation | New benchmark | Pure race | Contact |
|---|---:|---:|---:|---:|---:|
| Branch neural network | 0.02418 | **0.02191** | 0.02147 | 0.01099 | **0.02308** |
| Direct optimal-vig neural network | 0.02424 | 0.02218 | **0.02141** | **0.01001** | 0.02311 |
| Ridge fitted on 10,000 turns | 0.02640 | 0.02400 | 0.02387 | 0.01427 | 0.02544 |
| Existing S11 ridge | 0.02676 | 0.02463 | 0.02428 | 0.01506 | 0.02582 |
| Archive-trained, recalibrated cube life | 0.02726 | 0.02438 | 0.02485 | 0.01563 | 0.02639 |
| Position-dependent cube life | 0.02770 | 0.02501 | 0.02533 | 0.01458 | 0.02707 |
| Archive-trained, recalibrated board network | 0.02819 | 0.02620 | 0.02586 | 0.01523 | 0.02759 |
| Constant cube life by checker network | 0.02858 | 0.02596 | 0.02629 | 0.01504 | 0.02810 |
| Position-dependent jump volatility | 0.02974 | 0.02683 | 0.02754 | 0.01563 | 0.02945 |
| Janowski | 0.02952 | 0.02846 | 0.02951 | 0.01504 | 0.03174 |
| Janowski with probability and payout bounds | 0.03158 | 0.02846 | 0.02951 | 0.01504 | 0.03174 |

The paired 95% interval for the branch network's reduction in benchmark vig RMSE is **0.00708 to 0.00902** against current Janowski and **0.00232 to 0.00331** against current ridge. The direct network's advantage over the branch network on this test is **0.000056**, with a paired interval of **−0.00038 to +0.00049**. The branch network also prices each side of a cube offer. On the 2,583 turns permitting an offer it disagreed with the rollout's double/no-double choice 25 times, versus 55 for Janowski and 26 for current ridge. The two halves of the benchmark rollouts disagreed on 15 offers. Intervals jointly resample whole games. The quantity measured here is equity prediction error, in units of the current cube. [Intervals, decisions and rollout precision](artifacts/cube_vig_population_bounded_refresh/scores.json)

## What accounted for the gain

The table holds the 4,000 fresh rollout targets fixed and changes one input to the branch-network experiment at a time.

| Branch network treatment | Benchmark vig RMSE |
|---|---:|
| Original S11 inputs and original weights | 0.024169 |
| Corrected inputs and original weights | **0.021428** |
| Corrected inputs, refitted on original rollout targets | 0.021495 |
| Corrected inputs, refitted on refreshed rollout targets | 0.021468 |

The full refit scored 0.000040 worse than retaining the original weights on corrected inputs. The paired 95% interval for the refit's improvement was −0.000131 to +0.000052. Retraining on fresh labels did give a small improvement over retraining on old labels, 0.000027 with a paired interval of 0.000013 to 0.000041. The evidence supports keeping the branch architecture for cube decisions. There is no measured advantage to replacing an existing branch fit solely because the input probabilities are now bounded. [Controlled comparisons](artifacts/cube_vig_population_bounded_refresh/scores.json)

The original race reversal was driven by game 1167, turn 83. The reference vig was zero in both runs. With the original inputs, the branch network predicted +0.70546 because S11 treated a forced single loss as roughly −1.70546 cubeless. Correcting the input puts both equities at −1. On the original benchmark targets that one position accounted for 99.5% of the reduction in the branch network's squared error with its weights held fixed. Of the 4,000 benchmark turns, 91 changed cubeless equity by more than 0.000001 and 16 by more than 0.005. [Position and audit](artifacts/cube_vig_population_large/rebuilt_board_bounds_audit.json) · [Same-label comparison](artifacts/cube_vig_population_bounded/score_comparison.json)

For the 698 physical races, the branch network improves on Janowski by 0.00405 vig RMSE, with a paired 95% interval of 0.00279 to 0.00525. For the narrower set of 366 turns routed to the pure-race checker NN, branch scores 0.00770 versus Janowski's 0.00888. That subset's interval for improvement is −0.00055 to +0.00279. Physical race status and the probability evaluator used are separate recorded fields. [Race breakdown](artifacts/cube_vig_population_bounded_refresh/scores.json)

**Parameters.** All eleven families kept their original validation selections. The two neural models still select five epochs (branch) and ten epochs (direct). The 10,000-turn ridge penalty remains 4. The network-specific cube-life model still uses the native pip-count formula for pure races. Its mean contact cube life changes from 0.76511 to 0.76503. The position-dependent cube-life model's mean changes from 0.71265 to 0.71248, and the mean fitted jump volatility from 0.09076 to 0.09083. [Original fit](artifacts/cube_vig_population_large/models/lock.json) · [Refreshed parameters and distributions](artifacts/cube_vig_population_bounded_refresh/models/lock.json)

## Rollout checks and replay

Across all 16,000 sampled turns the refreshed reference vig changed by 0.000317 RMS, and six turns changed by more than 0.005. The largest change was 0.01593. On the benchmark the median absolute change was 0.000032 and the maximum was 0.01145. Every pooled reference retained its root cube action. Across the three partitions the refreshed references had zero detected cumulative or board-outcome violations at tolerance 0.000001. A separate same-platform Windows replay and a projection-only sensitivity isolate the effect of bounding the reported probabilities from the effects of changed checker choices and variance reduction. [Same-seed audit](artifacts/cube_vig_population_bounded/label_audit/REPORT.md) · [Projection-only refit](artifacts/cube_vig_population_bounded_pooled/pooled_sensitivity.json)

Parallelizor completed all 62,320 paired batches in 277 seconds from submission to final worker exit. The corrected Linux image agreed with Windows within 0.000008 on all checked fields across 24 same-seed batches. All 317 observed Spot hosts terminated. Estimated EC2 Spot cost was $7.85 including spare capacity, excluding storage and request charges. [Platform parity](artifacts/cube_vig_population_bounded_refresh/aws/parity.json) · [AWS receipt](artifacts/cube_vig_population_bounded_refresh/aws/receipt.json)

S11 exposes the refreshed branch network through `cube_vig="branch_net"`. Its saved package reproduced all 4,000 benchmark forecasts from both the pre-roll and flipped post-move perspectives within 0.000000060. It is S11's default; Janowski and ridge are also available. [Engine usage](../../CUBE_VIG.md) [Model package](artifacts/cube_vig_population_bounded_refresh/models/winner.pkl) · [Replay verification](artifacts/cube_vig_population_bounded_refresh/models/winner_replay.json)

From a built engine checkout, restore the frozen data, refit the validation-selected branch model, verify the public API and score new positions with the saved package. [Archive contents and dependencies](README.md#replaying-the-s11-model)

```sh
python experiments/cube_vig/restore_artifacts.py
python experiments/cube_vig/refit_branch.py
python experiments/cube_vig/verify_native_branch.py verify
python experiments/cube_vig/population_inference.py positions.jsonl --model experiments/cube_vig/artifacts/cube_vig_population_bounded_refresh/models/winner.pkl
```
