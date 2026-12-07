# Sampling cube vig from ordinary unlimited play

The primary quantity is the squared error of predicted vig on a randomly chosen occurrence in an ordinary unlimited game. The reference vig is full-game rollout cubeful equity less cubeless equity, from the same player's perspective and in units of the current cube. An occurrence counts every time the players reach the position, including a repeated board or a forced turn. This defines a per-position objective. A long game contributes more positions than a short one.

## What the historical experiment measures

The original experiment optimized expected error on curated, rolled decisions. One unit of weight per decision, shared among its retained candidates or cube branches, controls the influence of the candidate list length. Historical archives determined which decisions qualified. One source contained five-point matches, another used Paskogammon starts, and fourteen cohorts deliberately contributed rare or difficult unlimited positions. The ordinary unlimited component also screened for difficulty before obtaining reference rollouts. The following values are the fractions of parent weight in the frozen splits.

| Archive source | Training | Validation | Held out |
|---|---:|---:|---:|
| Standard unlimited | 21.74% | 10.84% | 16.12% |
| Five-point match | 24.87% | 12.48% | 18.68% |
| Paskogammon | 4.14% | 2.19% | 2.43% |
| Specialist collections combined | 49.25% | 74.48% | 62.77% |
| Snake collection alone (included above) | 9.65% | 0.00% | 0.00% |

In the underlying 500 standard-start games, the transcripts contain 19,607 checker rolls and 13,655 turns on which the on-roll player had cube access. The first pass kept 15,398 checker decisions and 2,244 cube decisions before deduplication. A checker decision needed two legal continuations with an equity spread of at least 0.001. The benchmark promoted close decisions to 3T at a best-versus-second gap below 0.05 and to a full rollout at a gap below 0.02. Only candidates with a rollout reference qualified for the vig study. Deduplication and the cross-split overlap purge also suppressed common states. Several classes of realized positions had zero chance of inclusion. Reweighting the available rollout rows by game plan cannot recover their mean error. [Historical generator](../../scripts/benchmark_money.py) Â· [Vig importer](prepare_data.py)

## A population frame for checker positions

Use complete trajectories, the checker play actually made, the true cube stake and ownership at that turn, and one record per nonterminal post-move occurrence. This includes plays followed by an immediate double and pass, forced plays, and a turn on which a player cannot enter from the bar. An alternative checker candidate and a hypothetical double/take have distinct counterfactual meanings and do not receive frequency from the actual game. For cube-action work, the companion frame records actual pre-offer turn starts separately. A decision-quality comparison can evaluate alternatives conditional on a sampled turn and use those turns as its denominator.

The post-move board and the opponent's next pre-roll cube position are two views of the same game state. All 15,982 nonterminal checker occurrences match the next turn-start record exactly after flipping board and owner. Only the 408 opening records have no preceding checker play. Give each state one occurrence weight. For the player who just moved, cubeful value equals minus the next roller's equity after optimal legal cube action. A forced no-double or accepted-double value is a conditional branch of that same decision. This distinction matters for the training target. The archived 1P checker scorer applied Janowski directly. The corrected checker scorer compares the next roller's legal cube actions at the parent-selected probabilities. Janowski's *Take-Points in Money Games*, equations (5)-(7) and Appendix 7 example 7-1a, illustrates this use of cube-state equities. [1P checker scoring](../../python/bgsage/analyzer.py) · [Cube decision](../../cpp/src/cube.cpp) · [Rollout post-move value](../../cpp/src/rollout.cpp)

Assign whole games to partitions before position sampling. Use uniform sampling without replacement across eligible occurrences within each partition. Weight the observations equally within each split and estimate uncertainty by resampling whole games. In a pooled estimate across partitions with different sampling fractions, weight each sampled observation by its partition population divided by its partition sample size. Keep naturally repeated positions in the estimand. For fresh evaluation rollouts, seeds should be independent across splits, including on repeated opening boards. Oversampled specialist archives can answer conditional questions about backgames separately.

I replayed all 500 archived standard-start games. Their historical generator used Sage Stage 9 at 3P for both players, began with the centered cube at 1, and drew the first roll as two independent dice. It allowed opening doublets. Removing the 92 games with opening doublets yielded 408 games with ordinary legal openings. Conditioning on an unequal opening roll preserves the usual distribution of opening rolls for these identical players. The generator enabled Jacoby and beaver analysis and executed double/take and double/pass. These games estimate the distribution under that historical play policy. The archive does not identify human or current-engine frequencies.

The reconstruction verified the original dice sequence, final result and cube stake in every retained game. The census comprises 15,982 nonterminal post-move positions, including 2,712 forced turns, 1,492 dances and 189 positions followed by a passed cube. Another 219 checker plays settled the game. Each partition contains complete games using their established historical assignments. The source hashes, checks and inclusion rules are recorded in the [sampling manifest](artifacts/cube_vig_population/manifest.json).

| Split | Games in frame | Played nonterminal endpoints | Uniform draw |
|---|---:|---:|---:|
| Training | 266 | 10,480 | 640 |
| Validation | 62 | 2,395 | 192 |
| Held out | 80 | 3,107 | 320 |

Applying the frozen S11R2 router to the historical played positions assigned 723 of 15,982 (4.52%) to any of the seven specialist networks. Containment received 301, deep backgame 124, middle backgame 125, double backgame 38, P3 89, massive backgame 46 and snake zero. These frequencies weight every played position equally. For the same seven networks, the original held-out checker decisions gave the specialists 64.58% of their weight. The 723 specialist occurrences arose in 51 games. All 46 massive backgame occurrences came from three games. The separate turn-start census preserves the actual cube actions, including 354 takes and 189 passes. [Checker census](artifacts/cube_vig_population/frame.jsonl.gz) · [Turn-start census](artifacts/cube_vig_population/cube_frame.jsonl.gz) · [Frozen draw](artifacts/cube_vig_population/draw.jsonl.gz)

The game split preserves independence of trajectories. Common openings and other positions can occur naturally in multiple games. The reference labeler shares simulation batches for identical states inside one partition and generates independent seeds across partitions. For an additional prospective test of models selected after inspecting the historical benchmark, use fresh games.

## Rollout labels and model selection

Freeze the selected position IDs before checking label availability. The overlap audit matches historical standard-game checker rows on the parent board, played endpoint, cube stake and owner, Jacoby, and beaver settings. It measures coverage of the quality-filtered archive used in the original study. Joining a matched historical result back to its occurrence preserves frequency. Scoring only the matched rows reintroduces the original selection bias.

Of the 1,152 originally drawn checker occurrences, 300 match the quality-filtered standard archive. The unfiltered full-rollout tier covers 363 when matching on parent and played endpoint. Requiring the actual dice as well gives 362. The held-out checker draw has 87 frozen-archive matches among 320 occurrences. On the full 15,982-position census, 4,231 occurrences have such a match. Historical labels come from the Stage 9 policy. The successor experiment canonicalizes the same ordinary turns to the next roller and generates fresh Stage 11R2 cubeful and cubeless references across the draw. Its data and scores are documented separately. [Original coverage audit](artifacts/cube_vig_population/archive_coverage.json) · [Pre-roll dataset](PREROLL_DATA.md) · [Population model comparison](PREROLL_MODELS.md)

A single specified reference policy across all sampled rows avoids confounding position difficulty with label quality. Save paired cubeless and cubeful estimates and the sampling uncertainty of their difference. Learn each model on population training labels, select model complexity on population validation labels, and then compare the frozen fits on the held-out sample. Old scores and optimal life indices remain results on the historical difficulty-enriched distribution. A separate specialist test can continue to measure rare-position accuracy. [Legacy benchmark results](REPORT.md)
