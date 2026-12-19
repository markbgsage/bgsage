# Stage 13 deep backgame cube rollouts

2026-12-19. MSVC Release, Python 3.14, Stage 13 v6.3. Baseline engine `e770af1` already separates no-double and accepted-double checker choices. See [the previous experiment](../s13_split/README.md). This experiment isolates a second effect, the value assigned to uncompleted games at the 3T horizon.

## Reproduction position

```python
from bgsage import BgBotAnalyzer

board = [0, 2, -2, -3, 2, 3, 3, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
         -2, -2, -2, -1, -1, -2, 0]

def run(depth, leaf, trials=360, seed=42, late=2):
    a = BgBotAnalyzer(eval_level="rollout", decision_ply=3, late_ply=late,
                      late_threshold=2, n_trials=trials, seed=seed,
                      truncation_depth=depth, truncation_ply=leaf)
    return a.cube_action(board, 1, "centered")

print(run(7, 3).equity_dt, run(17, 2).equity_dt)
for seed in (42, 1729, 1234, 8471):
    print(seed, *[run(d, p, 1296, seed, late).equity_dt
                  for d, p, late in [(7, 3, 2), (17, 2, 2), (0, 3, 2), (0, 3, 3)]])
```

The positive checkers roll first. The centered cube is 1, with Jacoby and beavers on. Equities use units of the original cube. One half-move is one player's checker play. All the rollout policies use the normal 1P first reply. Keeping the late depth at 3P retains the usual rollout shortcuts.

| Analysis | ND | DT | DT sampling SE | Decision |
| --- | ---: | ---: | ---: | --- |
| 3P | +0.79208 | +0.93095 | — | Double/take |
| 1T, unchanged | +0.81991 | +0.97128 | 0.00888 | Double/take |
| 2T, unchanged | +0.81653 | +0.97114 | 0.00733 | Double/take |
| Old 3T, 360 trials | +0.82881 | +1.01214 | 0.00736 | Double/pass |
| New 3T, 360 trials | +0.81742 | +0.97596 | 0.01512 | Double/take |
| Full, 1,296 trials, seed 42, late 3P | +0.79851 | +0.94730 | — | Double/take |
| Full, 5,184 trials, late 3P | +0.79090 | +0.93776 | 0.00566 | Double/take |

At the original seed 42, increasing the new simulation from 360 to 1,296 trials moves DT from +0.97596 to +0.95614. Playing those 1,296 trials to completion under the same policy gives +0.95560. Keeping late 3P then gives +0.94730. The decomposition depends on the order of these changes.

### What changed the value

A local diagnostic saved the pre-roll position and accumulated luck on the same 5,184 accepted-double paths at each cutoff. Each estimate is the leaf value in original cube units less luck up to that point. Settled trials carry their final adjusted value. For the paired SE, difference the trial estimates, stratify by seed and first roll, then divide the square root of the sum of stratum sample variances times stratum sizes by the total trial count.

| 3T play, four seeds | Mean DT | Sampling SE | Cutoff minus completion ± paired SE |
| --- | ---: | ---: | ---: |
| Seven plays then 3P | +0.99380 | 0.00196 | +0.03353 ± 0.00535 |
| Seventeen plays then 2P | +0.95725 | 0.00420 | −0.00301 ± 0.00399 |
| Same play to completion | +0.96027 | 0.00575 | — |

Previously, 5,144 trials were still live at seven plays. In 2,419 the taker had just one anchor left in the leader's home board. These contributed +0.02261 of the +0.03353 excess. Re-evaluating all live leaves with the public 3P search reproduced +0.99379. Explicit cube evaluation in ordinary contact gave +0.99542 and removing PubEval screening gave +0.99626. Re-ranking four close checker plays gave +0.98772. These diagnostics point to a systematic error in valuing unresolved contact at that horizon. They do not identify a specific bad weight or training label.

The remaining difference from a full rollout with late 3P includes a **play-strength effect**. On the same seeds, keeping the late depth at 3P moves full DT from +0.96027 to +0.93776. The new cutoff corrects the main horizon effect while keeping the 3T in-trial policy. More dice are sampled before evaluation, which increases sampling variance. An SE measures that variance and misses systematic errors.

## Choice of horizon and scope

On 24 development boards with 2–3 anchors, 360 trials per board, the mean paired DT excess was +0.0357 for 7 + 3P, +0.0047 for 7 + 2P and +0.0338 for 8 + 2P. The first and third options both leave the original trailer on roll at the nominal static horizon. Even at 17 plays, a 3P finish gave +0.0273 excess versus +0.0034 with 2P. Across the same boards with the roles reversed, 17 + 2P gave −0.0177 versus +0.0013 for 18 + 2P. These numbers describe the raw, pre-beaver take. They illustrate why both the length and the side on roll matter.

[The preset](../../cpp/include/bgbot/direct_cubeful.h) simulates through the original leader’s ninth play. Its 2P search then averages over the original trailer’s next roll. The choice depends once on the starting board, independent of equity, dice, cube owner and eventual anchor breaks. This preserves common rolls and standalone branch equivalence. Original checker comparisons still evaluate all moves on a common 7 + 3P schedule.

A first candidate used contact regimes 13–16. On a separate 60-position panel, average DT bias changed from +0.00972 to −0.00446, but mean absolute error (MAE) went from 0.01942 to 0.01950. On the 17 deep backgames, MAE fell from 0.03169 to 0.02355. Across the other 43 boards it rose from 0.01456 to 0.01790. We therefore limited the preset to the existing deep backgame class (regime 13), excluding massive backgames. The 60 boards informed this choice. A further 36 deep backgames were reserved for independent confirmation after narrowing the rule.

The change applies to Stage 13 v6.3 3T cube analysis for unlimited games with gammons enabled and a cube limit above 1 or no limit. Matches, gammonless, fixed cube 1, Stage 14, other levels and custom rollouts are unaffected. Use `eval_level="rollout"` for explicit depths. Named Python presets choose their own depths. The C++ policy is in `analyze_cube_rollout`, above the common simulation driver.

## Comparison against independent dice

[benchmark.py](benchmark.py) uses the original 24 development positions and the XG panels from [s13_split](../s13_split/README.md). It draws new positions from `backgame_ref_positions/benchmark` by board structure and a deterministic hash of the record key. Old move and cube labels from that corpus are discarded. The 60 centered positions include six per pair from 21 through 54. The 20 trailer-on-roll positions are genuine redouble decisions. The 36 further centered positions include 12 each with 1–2, 1–3 and 2–3 anchors, excluding all previous panels, the reported board and their reversals.

Each centered backgame reference uses 1,296 full trials. The trailer redoubles use 648. The rollout follows the same in-trial policy with independent seeds. A standalone post-take run on all 60 centered positions reproduced the paired full DT exactly. We undo the automatic beaver multiplier for uncapped ordinary-take comparisons. The following figures measure agreement with this policy. They include sampling noise in both the reference and the candidate and do not establish optimal play.

| Panel | Count | ND MAE before → after | DT MAE before → after | Mean DT bias before → after |
| --- | ---: | ---: | ---: | ---: |
| Fresh deep confirmation | 36 | 0.01424 → 0.01079 | 0.03190 → 0.01707 | +0.02889 → +0.00140 |
| Ten anchor pairs, used for scope | 60 | 0.01282 → 0.01212 | 0.01942 → 0.01711 | +0.00972 → +0.00278 |
| 2–3 development | 24 | — | 0.02996 → 0.01826 | +0.02711 → −0.00293 |
| Trailer redoubles | 20 | 0.01846 → 0.01744 | 0.04215 → 0.04031 | −0.00816 → −0.01639 |

On the 36 new boards DT MAE fell 46.5%. A paired bootstrap over boards, stratified by anchor pair with 4,000 resamples, gave a 95% interval of 0.00834–0.02182 for the reduction. DT improved on 25 and worsened on 11. The median reference SE was 0.01340. DT MAE fell from 0.03961 to 0.01393 for 1–2, 0.02559 to 0.01719 for 1–3, and 0.03048 to 0.02009 for 2–3. The reference and old preset disagreed once at the take/pass boundary, and the new preset agreed in all 36 cases. One decision change is too little to establish a general gain in playing strength.

Only three of the 20 trailer redoubles used the extension. The aggregate absolute error fell slightly, but the mean signed error grew more negative. Estimates for this orientation remain uncertain. Neither the 60-position nor the 20-position MAE change excludes zero at 95%.

The external XG sample did not include a qualifying deep cube position. All 282 3T cube outputs matched the baseline (DT MAE 0.01760, cube PR 0.37137), as did the 48 checker choices (PR 0.13859). Both 1T and 2T reproduced every recorded output on the 282 XG cubes, 48 checker positions, 24 development and 60 ten-pair positions. These are controls for unaffected paths. The [regressions](../../tests/test_stage13_rollout_branches.py) also compare raw batch results with explicit horizons, cover both orientations, verify the fixed horizon for individually upgraded checker moves and check the match, gammonless, Stage 14 and custom settings.

## Speed

After the accuracy jobs stopped, four disjoint blocks alternated the old and new builds in separate warmed processes. Each position used 16 threads and 360 trials. Every timed result matched its build's accuracy result.

| Stage 13 3T cube sample | Positions | Before | After | Mean change | Range of block ratios |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deep confirmation | 36 | 687.9 ms | 909.4 ms | +32.2% | 1.225–1.397 |
| XG controls | 40 | 378.7 ms | 388.3 ms | +2.5% | 0.957–1.059 |

The longer simulation costs about 0.22 seconds per deep decision on this machine. The small change on the unaffected controls varied in sign. These measurements do not estimate the frequency of deep backgames or production latency.

## Reproduction details

The commands at the top of [benchmark.py](benchmark.py) use the same model and source boards for both extensions. Generate the panels first, then compute full references, evaluate both builds and run the timing comparison separately. The production preset is in [direct_cubeful.h](../../cpp/include/bgbot/direct_cubeful.h). Individual checker re-evaluations use [direct_cubeful.py](../../python/bgsage/direct_cubeful.py).

| Input | SHA-256 prefix |
| --- | --- |
| Baseline cp314 | `a84a6dfd0362b2fc` |
| New cp314 | `ba555547fee2ba9b` |
| Weights | `37fe7c598f82e99f` |
| Ten-pair panel including earlier controls | `4c3e4c2ce3f94185` |
| Trailer redoubles | `267fc60a1eaf4329` |
| Deep confirmation | `ceb5f56b9e57cf3c` |
