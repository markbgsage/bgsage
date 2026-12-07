# Prospective pre-roll cube-vig fits

The primary error is predicted vig minus rollout vig on a randomly sampled nonopening turn start. Each position is in the roller's perspective and carries one unit of weight within its split. The target is optimal cubeful equity less the *separate cubeless rollout*. All candidates subtract the same production 1P cubeless equity from their predicted optimal value. Scoring also compares their assembled cubeful equity directly with the cubeful rollout. This distinction matters on a position where the outcome network misjudges the cubeless game. [Sampling frame](POPULATION.md) · [Rollout estimator](preroll_labels.py)

## Prediction and rules

Each candidate estimates the no-double continuation and the continuation after a forced take. The latter is estimated in units of the doubled cube with the opponent owning it, then multiplied by two to report a forced DT value at the original stake. If beavers are available, the receiver chooses the lesser of DT and twice DT, from the roller's perspective. Passing is worth exactly +1 to the roller. A roller with cube access takes the higher of ND and the offered double after the receiver's optimal response. An opponent-owned cube forces ND. An owned position where playing on is worth more than a cash can therefore exceed +1.

The four models use board-valid, nested outcome probabilities. Their continuation values also respect game-specific payout limits. A checker already borne off precludes a gammon loss, and a pure race without a checker on the bar or in the far home board precludes a backgammon loss. The corresponding constraints apply to wins. Centered Jacoby provides a guaranteed range of [−1, 1] at the original cube. After turning the cube, all legal gammon and backgammon awards apply. The ownership sign guard uses the clipped production cubeless estimate as a proxy for true cubeless equity. The raw production control remains available alongside the probability-and-bound-corrected control. [Native parity and input extraction](population_model_inputs.py) · [Models and scoring](population_models.py)

## Four trainable alternatives

| Model | Structure | Validation choices |
|---|---|---|
| Network cube life | Learn one pooled contact offset on the logit of the native life index, plus shrunk contact-network offsets. Pure race and bearoff retain the native pip rule. | Pooled only or network offsets at two shrinkage strengths. |
| Position-dependent cube life | A bounded logistic life index from win and gammon probabilities, pips, race status, bar/off counts, hit exposure, and back-checker locations. Both continuation heads use the same index. | Two slope penalties. |
| Jump volatility | The linear Higgins jump continuation for the current ownership and for a forced take. Estimated volatility is between 0 and 0.30. | One global volatility or a smooth logit model with two slope penalties. |
| Direct continuation correction | A shared vig-residual function offsets guarded Janowski ND and taken branches. Its inputs include the continuation's ownership, Jacoby status, native endpoints and board summary. The small neural version adds the native 244 board inputs and a 16-unit tanh layer. | Ridge with two penalties or a small neural network at 30 or 90 epochs. |

Training uses only complete training-game labels. The nonlinear models fit error in the primary optimal-vig target and auxiliary no-double and forced-take targets. The direct ridge variant fits the two continuation residuals. The auxiliary DT loss uses positions where a double is legal. Calculations in the DT loss use units of the doubled cube. The candidate grids and random seed are in the source. The selection rule takes the lowest equal-occurrence validation vig RMSE in each family, with ties settled by the listed order. All four chosen models then predict the full label-free draw. The distinct score command reads test labels after the weights and predictions have been frozen. Paired intervals resample whole games.

## Results on the primary population sample

The 640 training, 192 validation and 320 held-out occurrences came from disjoint games. The held-out sample represented 71 games. Smaller errors are better. All values are in units of the current cube. [Fit and validation results](artifacts/cube_vig_population_preroll/models/fit.json) · [Primary benchmark and paired intervals](artifacts/cube_vig_population_preroll/models/score.json)

| Predictor | Validation vig RMSE | Test vig RMSE | Test cubeful equity RMSE |
|---|---:|---:|---:|
| Production Janowski | 0.03684 | 0.03486 | 0.05791 |
| Janowski with outcome and payout guards | 0.03689 | 0.03493 | 0.05787 |
| Network-specific cube life | 0.03240 | 0.02952 | 0.05399 |
| Position-dependent cube life | 0.03175 | 0.02825 | 0.05283 |
| Position-dependent jump volatility | 0.03403 | 0.03128 | 0.05484 |
| Direct continuation correction, ridge | 0.02985 | 0.02748 | 0.05284 |

Each fitted alternative reduced held-out vig RMSE relative to production. The paired 95% interval for the ridge improvement was 0.00480 to 0.00975. The 16-unit direct neural net overfit this training sample. Extending training from 30 to 90 epochs lowered training vig RMSE from 0.0100 to 0.0066 while raising validation RMSE from 0.0351 to 0.0395. A constant jump volatility reached 0.03673 on validation, compared with 0.03403 for the position-dependent fit.

The wider validation comparison selected a cube-life model transferred from the historical archive and recalibrated on this sample. It achieved 0.02921 validation vig RMSE, 0.02714 held-out vig RMSE and 0.05251 held-out cubeful equity RMSE. [Validation selection](artifacts/cube_vig_population_preroll/selection/selection.json) · [Frozen predictions scored on the primary test](artifacts/cube_vig_population_preroll/selection/test_scores.json)

## Reproduction

The inputs use the current prospective S11R2 build. Set `BGSAGE_BUILD_DIR` to the recorded build directory. The production native-module hash, 21 weight hashes, bearoff hash and frozen input hash are in the feature manifest. From the engine checkout run

```powershell
python experiments/cube_vig/population_models.py features
python experiments/cube_vig/population_models.py fit
python experiments/cube_vig/population_models.py score
python experiments/cube_vig/population_models.py predict --positions path/to/pre_roll_positions.jsonl
```

The prediction command needs ordinary unlimited, nonterminal pre-roll states with the input fields from the sampler. It needs no rollout result, historic action, parent board, or network label. Each output gives the production cubeless estimate and each model's ND, forced DT before a beaver, optimal CF and vig. [Feature manifest](artifacts/cube_vig_population_preroll/models/features.json)
