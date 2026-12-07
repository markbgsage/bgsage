# Cube vig on a larger sample of ordinary unlimited games

The question is how accurately an estimator can predict the optimal cubeful equity minus the cubeless equity on a turn reached in ordinary unlimited play. The benchmark scores the next roller before a cube offer or dice roll. The same position immediately after the previous checker play has the opposite signed vig for the mover.

The [follow-up with bounded S11 probabilities](BOUNDED_REFIT.md) repeats the entire fit and both rollout policies on the same turns. The branch neural network retained its validation lead and scored 0.02147 overall and 0.01099 on the 698 race turns. The results below document the original evaluator.

## Result

The branch neural network won validation and had the lowest vig RMSE on the independent 4,000-turn benchmark. It reduced error by 18.1% relative to Janowski and 9.7% relative to the existing S11 ridge option. The neural network trained directly on optimal vig was statistically tied with the branch network. It achieved slightly lower mean absolute vig error and cubeful equity RMSE. The branch model also supplies the two values needed to price a cube offer. [All scores, paired intervals and cube decisions](artifacts/cube_vig_population_large/scores.json) · [Frozen selection and learning curves](artifacts/cube_vig_population_large/models/lock.json)

| Model | Validation vig RMSE | Benchmark vig RMSE | Benchmark vig MAE | Benchmark cubeful RMSE |
|---|---:|---:|---:|---:|
| Branch neural network | 0.02192 | **0.02418** | 0.01428 | 0.04391 |
| Direct optimal-vig neural network | 0.02229 | 0.02424 | **0.01415** | **0.04374** |
| Ridge fitted on 10,000 turns | 0.02405 | 0.02640 | 0.01544 | 0.04548 |
| Existing S11 ridge fitted on 640 turns | 0.02470 | 0.02676 | 0.01616 | 0.04577 |
| Archive-trained, recalibrated cube life | 0.02441 | 0.02726 | 0.01550 | 0.04643 |
| Position-dependent cube life | 0.02505 | 0.02770 | 0.01668 | 0.04701 |
| Archive-trained, recalibrated board network | 0.02624 | 0.02819 | 0.01677 | 0.04729 |
| Cube life by checker network | 0.02599 | 0.02858 | 0.01722 | 0.04763 |
| Janowski | 0.02848 | 0.02952 | 0.01890 | 0.05089 |
| State-dependent jump volatility | 0.02686 | 0.02974 | 0.01817 | 0.04820 |
| Janowski with probability and payout bounds | 0.02850 | 0.03158 | 0.01911 | 0.04965 |

The paired 95% interval for the branch network's vig RMSE improvement was 0.00004 to 0.00883 against Janowski, 0.00200 to 0.00325 against the existing ridge, and 0.00166 to 0.00287 against the refitted ridge. Against the direct optimal-vig network it was −0.00033 to +0.00047. On the 3,828 turns whose board and cube state were absent from training and validation, the branch network scored 0.02432 versus 0.02976 for Janowski. The choice of whether to offer differed from the pooled rollout on 25 of 2,583 legal-offer turns with the branch network, 26 with the existing ridge, and 55 with Janowski. The rollout's two independent halves disagreed on 15 root actions. Playing strength was not measured.

The winner uses 244 checker-board inputs and 26 position and cube inputs. A 16-unit tanh layer predicts one correction to the bounded Janowski branch equity. The weights are shared across no-double and accepted-double positions. Validation selected five training epochs. In a separate fixed-recipe learning curve the 30-epoch branch network fell from 0.02881 at 640 training turns to 0.02410 at 5,000 and 0.02383 at 10,000. The fixed-penalty ridge scored 0.02473, 0.02411 and 0.02410 at those sizes. The released research package reproduces the forecasts from both perspectives. [Winner package](artifacts/cube_vig_population_large/models/winner.pkl) · [Pre-roll and post-move replay](artifacts/cube_vig_population_large/models/winner_replay.json)

**Pure races.** On 3,302 contact turns the branch network scored 0.02306 versus 0.03175 for Janowski. On 698 physical races it scored 0.02887 versus 0.01504. One board accounts for the reversal. On game 1167, turn 83, the roller has three checkers off and twelve left, and the opponent's last two checkers are on their ace point. The roller must lose a single, with both equities −1 and vig zero. The raw 1P evaluation assigned a 70.35% probability to losing a gammon even though the roller had borne off. Janowski returned approximately −1.70546 for both equities, yielding zero vig. The branch network returned the correct cubeful value of −1 and subtracted the erroneous cubeless value, producing +0.70546 vig. All 576 reference paths agreed. The frozen benchmark counts this error. With the subsequent native S11 probability correction, both Janowski and ridge return −1 for both equities on this position, and the offline branch network also gives zero vig with the corrected inputs. [Replay on the frozen positions](artifacts/cube_vig_population_large/rebuilt_board_bounds_audit.json) As a sensitivity check, the other 697 races scored 0.01099 for the branch network and 0.01505 for Janowski.

As a separate post-hoc check, we priced guaranteed single losses exactly for every estimator when both players had borne off, the roller had more than four checkers left in a pure race, and the opponent's only remaining checkers were one or two on their ace point. This caught 20 test turns, all with rollout cubeless and cubeful equity exactly −1. All 4,000 turns remained in the calculation. Overall vig RMSE became 0.02145 for the branch network and 0.02952 for Janowski. In the 698 races it became 0.01098 and 0.01504 respectively. This diagnostic rule was identified after examining benchmark outcomes. [Outlier, reference checks and sensitivity for every model](artifacts/cube_vig_population_large/race_diagnostic.json)

## Sampling design

| Partition | Fresh source games | Eligible turns | Sampled turns | Games represented | Physical races in sample |
|---|---:|---:|---:|---:|---:|
| Training | 4,000 | 173,280 | 10,000 | 3,391 | 1,644 |
| Validation | 800 | 34,493 | 2,000 | 676 | 328 |
| Benchmark | 1,600 | 68,079 | 4,000 | 1,359 | 698 |

Each game starts from the standard position. Both seats use the frozen S11R2 2P Janowski policy with Jacoby and beavers and an uncapped cube. Each partition has its own game seeds and draw key. Within a partition, every nonopening turn has the same inclusion probability, including turns where the opponent owns the cube and turns that end in a pass. Games remain intact when assigned to partitions. Natural repetitions keep their frequency in the score. The sampled board, owner and cube value are recorded before any action. The generator replays game records to check moves, dice, cube ownership and settlements. [Sampling code](large_draw.py) · [Frozen sampling plan](artifacts/cube_vig_population_large/sampling_plan.json)

## References and comparison

The reference policy uses full-game 2P rollouts for both cubeful play and genuinely cubeless play. Every distinct state within a partition receives four independent batches of 144 dice paths per policy. A batch pairs the two policies on the same dice. A legal double has a separate accepted-double value. The reference pools the batches before choosing the roller's best legal action and computing vig. Labels, standard errors and cube branches are saved per occurrence. [Reference computation](preroll_labels.py) · [Large-panel label generation](large_labels.py)

Training fits the model parameters. Validation selects hyperparameters within each family and the overall model by vig RMSE. All candidates get the same exact cubeless and cubeful values where every legal checker play on every roll immediately settles for the same award. The two production controls are the existing Janowski method and the previously fitted 640-turn ridge. Other candidates include a bounded Janowski control, network-specific or position-dependent cube life, jump volatility, a refitted ridge, two direct neural estimators and two archive-trained models recalibrated on the fresh training turns. The model lock saves all fitted models and test predictions before the scorer reads test labels. [Prespecified model grid](large_fit_plan.json) · [Fitting and selection](large_population_fit.py)

The primary metric is per-turn vig RMSE in units of the original cube. Secondary metrics include vig MAE, cubeful equity RMSE and error by physical race, contact and cube ownership. The paired intervals resample whole source games. The test also reports naturally recurring positions and scores positions absent from both development draws separately. [Held-out scorer](population_large_score.py)

## Rollout execution and datasets

The dataset uses 62,320 rollout batches across 15,580 distinct states counted within their respective splits. Each state received four independent batches. Windows produced 7,892 retained validation batches and 125 retained training batches. AWS supplied the remaining 38,675 training batches and all 15,628 benchmark batches. When both platforms returned a scheduled batch, the local result was retained once. The local and AWS evaluators used identical weights, bearoff database, policies and trial seeds. A prospective 24-batch comparison matched all root actions. Every checked equity, probability and standard error differed by less than 0.00002. [AWS and Windows comparison](artifacts/cube_vig_population_large/cloud_parity/result_comparison.json) · [Shard checks and merge](large_shards.py)

Parallelizor completed the bulk job in 164 seconds from submission to the last worker exit, after image preparation and a separate pilot. All 384 sixteen-vCPU Spot jobs succeeded. The final host-lifetime estimate was $8.04 for EC2 Spot across all observed cluster hosts, including idle capacity. All 314 observed hosts terminated. The estimate excludes storage, requests and registry charges. [AWS execution receipt](artifacts/cube_vig_population_large/aws/receipt.json)

The downloadable rows include the sampled state, split, game, rollout references, cube branches and Monte Carlo precision. [10,000 training turns](artifacts/cube_vig_population_large/train/train.jsonl.gz) · [2,000 validation turns](artifacts/cube_vig_population_large/validation/validation.jsonl.gz) · [4,000 benchmark turns](artifacts/cube_vig_population_large/test/benchmark.jsonl.gz)

## Reproduction

From the engine checkout, run `python experiments/cube_vig/large_games.py SPLIT` followed by `python experiments/cube_vig/large_draw.py SPLIT` for each of `train`, `validation`, and `test`. Then run

```text
python experiments/cube_vig/large_draw.py combine
python experiments/cube_vig/large_labels.py
python experiments/cube_vig/large_population_fit.py lock
python experiments/cube_vig/population_large_score.py
```

The research uses the archived Python 3.14 evaluator under `logs/cube_vig_population_preroll/native`. Its SHA-256 is `a11a9f77404c61308553728d36a94099632c6c4405948891b8b875a48762fd50`. Checkpointed batches permit the label step to resume after an interruption.

To use the selected research model on new positions, supply JSONL records with `board`, `perspective`, `owner` and `cube_value`. For post-move checker analytics using a parent-selected cubeless estimate, also supply `parent_board` and pass `--add-to-checker-base`.

```text
python experiments/cube_vig/population_inference.py positions.jsonl --model logs/cube_vig_population_large/models/winner.pkl --settle-certain
```
