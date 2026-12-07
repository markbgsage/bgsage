# Frozen S11 cube-vig rule-transfer data

There are 80,000 forecasts, one per original draw occurrence and rule setting. Each of the four alternative settings has fresh rollout labels for the **test split only**. The two transfer formulas fit no new parameters. The held-out labels have now been scored. A future model fitted to these labels needs a fresh evaluation split.

| File | Contents |
|---|---|
| `forecasts/{train,validation,test}.jsonl.gz` | 50,000, 10,000 and 20,000 forecasts. The decompressed streams have the exact pre-scoring SHA-256 locks in the manifest. Each original occurrence gives five consecutive settings. |
| `plan.jsonl.gz` | The 62,512 additional scheduled jobs, in submitted order, with the actual pre-roll board, roller's relative cube ownership, cube value, away scores, rules, replicate and seed. Four 144-game batches per distinct state and setting. |
| `batches.jsonl.gz` | One raw statistical result per scheduled job, in the same order. The outer keys are `split`, `state`, `rep` and `scenario`. The `payload` retains all numerical outputs of that batch and its seed. |
| `scores.json` | The five rule sets' held-out results, paired whole-game bootstrap intervals, branch scores, and disaggregated scores. |
| `audits/` | Windows/Linux rollout checks, independent public-API forecast check, and the 96-row held-out check with independently played match cube branches. |
| `manifest.json` | Compressed and uncompressed SHA-256 digests, original draw and model locks, trial configuration, checker weights and native engine digests, and the pooled 20,000-target ledger digest. |

Use the canonical [original data](../artifacts/cube_vig_population_bounded_refresh/) for board arrays, source game, original turn ID, split and sampling weight. Its `test/benchmark.jsonl.gz` supplies the already published unlimited Jacoby-on/beavers-on reference. Its `test/labels/batches.sqlite.gz` contains the original seed-level rollout outputs. All these inputs are pinned in the manifest.

**Joining the files.** Forecast `id` identifies a sampled **occurrence**. Forecast `state` equals `sampling_state_id` on the corresponding original draw. Plan and rollout `state` equal `state_key` on the corresponding original benchmark row. Use the benchmark row to translate the two state hashes. Join fresh results to scheduled jobs using `(split, state, scenario, rep)` and verify `payload.seed == plan.seed`. Group by `(state, scenario)` to pool the four replicates, then join those pooled references back to **every** occurrence for scoring. The 4,000 test occurrences contain 3,907 distinct states.

**Units and branches.** Every output is in the roller's perspective. In unlimited games the equity unit is the current stake. At match scores a single win and single loss at the root stake map to +1 and −1. The actual match winning chance of the cubeless rollout is recorded in `cl_mwc`. `nd`, `dt` and `dp` denote no double, ordinary accept and pass, all in root units. A live state's hypothetical accept is scored only when the plan indicates a legal offer. A dead state has a null accept and exactly `nd == cl`. `cl` uses the five bounded probabilities from fixed-stake checker play. Their order is win, gammon win, backgammon win, gammon loss, backgammon loss. Gammon probabilities include backgammons. `cl_scalar` is its separate scalar variance-reduced diagnostic. `cf_policy_cl` uses cube-aware checker play. `native_*_se` are single-batch native diagnostics. The scorer uses paired whole-game intervals.

The archive can be verified and scored from an engine checkout with Python 3.12+, NumPy and threadpoolctl. Verification uses the engine's checked-in match equity table. Scoring rebuilds both primary and independent-branch reports in a temporary directory. The optional output folder keeps those reports and the complete per-turn reference ledger for downstream work.

```sh
python experiments/cube_vig/archive_rule_transfer.py verify
python experiments/cube_vig/archive_rule_transfer.py replay --output logs/replayed_rule_transfer
```

[Experiment protocol and results](../RULE_TRANSFER.md) · [Scoring implementation](../score_rule_transfer.py) · [Archive and replay implementation](../archive_rule_transfer.py)
