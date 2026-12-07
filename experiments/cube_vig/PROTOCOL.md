# Cube-vig benchmark protocol

Primary target is the signed correction, per current cube and from the archived player's perspective. Subtract the rollout cubeless equity from its cubeful reference. Each estimator takes only production 1P features and returns cubeful equity. Subtract the same production cubeless equity from every estimator before scoring. This isolates vig from the existing network's win/gammon prediction error. Score-aware cubeless MWC is converted to normalized equity at the same cube as the reference for match rows. Centered Jacoby unlimited rows use full gammon-inclusive cubeless equity as the base.

## Population scope

The frozen comparison below applies to the historical challenge set. The current ordinary unlimited-play objective samples actual checker-position occurrences uniformly, with separate game-level splits. [Population protocol and audit](POPULATION.md)

## Primary comparison

Use all held-out rows and weight each parent decision equally. Divide a parent's weight among its retained endpoints. The primary metric is root-weighted vig RMSE. Record MAE, signed bias, and the RMSE of the assembled 1P cubeful equity against the rollout CF as secondary metrics. Report paired differences in RMSE with 3,000 bootstrap samples of whole games, matches or specialist families. Intervals are pointwise, conditional on the fitted models and archive mix. Break out ordinary unlimited, Paskogammon, five-point match, and specialist reference families. Report active cube rows alongside the aggregate.

## Frozen choices

- Split historical archives by game seed within each source. Split specialist archives by complete family, and remove parent decisions whose boards or rolled endpoints cross a partition in either orientation. A hash-pinned manifest identifies the resulting splits. Only independently simulated candidates and eligible cube branches qualify.
- Use native Stage 11R2 probabilities from the evaluation path appropriate to the row. Training and model selection may use train and validation rows respectively. Exclude the test rows from both processes. Freeze serialized fits before computing held-out metrics. Never trim truth to fit estimator bounds.
- Test a boosted constrained life index, the linear Higgins jump model with constant and conditioned volatility variants, a small board-input neural net, and a residual estimate from nearby training positions. Give the jump model the option of transferring its unlimited implied life index to match-play endpoints. Its constant-volatility fit is an additional control.
- For each input constrain the new models' final CF to rule-based payout limits and, for an owned cube, the option sign relative to the same 1P cubeless estimate. Collapse known dead or terminal states. The learned life index also interpolates between the native dead and live endpoints. For other methods the Janowski interval is a model diagnostic. Report the fraction of held-out labels outside it, both with 1P probabilities and with archived rollout probabilities.
- The saved reference selection favors close choices and intentionally includes difficult backgames. Report the observed archive mix, dependence within games and families, and reference limitations. Results concern approximation error on this corpus. No model is selected for release by this experiment.
