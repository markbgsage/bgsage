# Rollout label sensitivity to S11 probability bounds

Existing references are adequate for comparing model errors at this benchmark’s precision. A same-seed reroll on a proportional random sample changed cube vig by 0.000122 RMS. The RMS of the original labels’ jackknife standard errors on those same positions was 0.01113. A version-exact dataset for the revised rollout policy would require rerunning all 62,320 paired batches.

## Paired rerolls

We sampled 60 training, 12 validation and 24 test turns by hashing a fixed audit tag and the frozen occurrence ID within each split. The sample includes 15 physical races and 81 contact positions. Each build replayed all four original 144-trial batches per turn. The archived and rebuilt Windows engines used identical S11R2 weights, bearoff database, Janowski cube policy, 2-ply checker and cube policies, full-game rollout configuration and seeds. Each batch paired the cubeful and cubeless policies on the same dice stream. Changes below are measured in units of the active cube.

| Quantity | Mean change | Median absolute change | Mean absolute change | RMS change | 95th percentile absolute change | Largest absolute change |
|---|---:|---:|---:|---:|---:|---:|
| Cubeless equity | −0.000006 | 0.000019 | 0.000069 | 0.000150 | 0.000182 | 0.000870 |
| Cubeful equity | −0.000003 | 0.000003 | 0.000043 | 0.000094 | 0.000168 | 0.000547 |
| Cube vig | +0.000003 | 0.000028 | 0.000064 | 0.000122 | 0.000239 | 0.000752 |

The largest absolute vig change among the 15 randomly selected races was 0.0000021. Seven additional diagnostic positions included the known forced single loss and large projection changes from each split. Their largest absolute vig change was 0.001706 at validation game 506, turn 48. Test game 1167, turn 83 retained cubeless and cubeful equity of −1 and vig of zero. The roller’s offer decision agreed across engine builds on all 103 positions. Every rebuilt batch’s output probabilities satisfied the tested board and nesting constraints. The maximum difference between the reported cubeless equity and the value derived from those probabilities was 0.000000097.

## Where the changes enter

The published estimator averages no-double equity, accepted-double equity, and an independently simulated cubeless equity over the four batches. It selects the best legal cube action from the pooled branches and subtracts the pooled cubeless equity. It also averages the five outcome probabilities across batches. The results for all 16,000 original turns were reconstructed from their stored batches.

The revised engine projects outcome probabilities after each call’s 144 variance-reduced trials and updates the cubeless scalar when its probabilities change. The native ND and DT values have their own estimator. Changes inside the rollout can affect checker and cube decisions and variance-reduction terms, which can change both final equities even with the same random seed.

Holding all 62,320 original paired batches and their decisions fixed, projecting their cubeless probability vectors before averaging changes the resulting 16,000 vig values by 0.000022 MAE, 0.000094 RMS and at most 0.001647. This separately measures the effect of the final probability projection. A projection of the 576-trial pooled probability vector is a different estimator because clipping is nonlinear.

Most published batches came from Linux. Comparing the archived Windows rerun with the published vig on the random sample gave 0.000060 RMS and 0.000409 maximum absolute difference. Using the rebuilt Windows output against the published targets directly gave 0.000145 RMS. The principal old/new comparison uses a common platform to avoid attributing those runtime differences to the bounds. The 96-position sample estimates typical effects and cannot exclude rare larger shifts elsewhere in the full population.

[Reproduction script](../../../bounded_label_audit.py) · [All metrics and individual comparisons](audit.json) · [Source hashes, selection and scheduled seeds](panel.json)
