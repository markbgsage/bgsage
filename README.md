# The Open Sage Backgammon Bot Engine Library

Open Sage is a "backgammon bot engine" - that is, a library that you can ask questions like "what's the best
move in this situation, with all the analytics to back it up", or "is this a double, and if so, is it a take or a pass 
(including analytics)?".

## What it Contains

Complete, seeded game and match simulation is available through
`from bgsage import simulate_game, simulate_match, GameConfig`. It records
positions, dice, cube actions and scores for custom research. See
[SIMULATION.md](SIMULATION.md) for examples, policy customization and rules.

Run Sage against Sage at independently chosen evaluation levels with
`python -m bgsage.h2h --a 1P --b 2P --games 100`. The runner reports
raw and dice-luck-adjusted points per game and standard errors on the same
games. See [H2H_LUCK_ADJUST.md](H2H_LUCK_ADJUST.md#run-sage-vs-sage) for setup
and report details. Add `--match-length 7` to play complete matches, from 0-0 or
[from any score and position](H2H_LUCK_ADJUST.md#start-in-the-middle-of-a-match).

An independently installed GNU Backgammon CLI can play either side. Add, for
example, `--bot-b gnubg --b 2P` to select GNUbg's native 1-ply search.

On Windows, an independently installed eXtreme Gammon 2 can also play either
side through Batch Analyze. [XG setup and example](H2H_LUCK_ADJUST.md#run-sage-vs-xg)
`bgsage.xg_direct` calls XG's engine directly, for much faster matches and for
analyzing your own positions in Python. [Direct XG analysis](XG_DIRECT.md)

It is a joint Python/C++ library that includes:

* A neural network-based backgammon bot.
* Neural network training framework using both self play and supervised learning, including training code, benchmark scoring, with customizable inputs. Uses your NVIDIA GPU (via CUDA) if you have one.
* The post-training weights for several different versions of the bot engine.
* CPU-parallel search and simulation. See the [multi-ply search specification](MULTI-PLY.md) and the [rollout specification](ROLLOUT.md).
* Test framework.
* VIBING.md: information on how to use Claude Code-style tools to interact with and change it, and how to submit changes back to us (the maintainers). Most of this code was written by Anthropic's Claude Code and OpenAI's Codex.

## What Evaluation Levels Does It Support?

The engine follows the XG/eXtreme Gammon ply convention. A 1-ply evaluation uses the neural network, or the exact bearoff database when applicable. Each additional ply looks ahead one turn and averages over the 21 distinct dice rolls with their probabilities. The CPU cost depends on the position, the requested analytics and the number of threads.

It supports truncated rollout calculations, where it simulates the game several turns into the future and then stops the simulation, using bot evaluations at the leaves.

It also supports full rollout calculations, which are simulations playing out the game over and over to completion. 

Truncated and full rollouts both include variance reduction and efficiently parallelize on CPUs.

## What are Its Interfaces?

The engine exposes Python and C++ interfaces. In Python, import `BgBotAnalyzer` from `bgsage`, create an analyzer with `eval_level="3ply"` and reuse it across positions to keep the model loaded. Pass `parallel_threads` to set the worker count. Each analytics call takes one 26-element board and the cube and match context relative to the player whose perspective the board represents.

* `choose_move(board, die1, die2, ...)` selects one board for unlimited play and returns `None` on a forced pass. Unlimited simulation and head-to-head games use this by default.
* `checker_play(board, die1, die2, ...)` ranks legal moves by equity and gives post-move probabilities and the evaluation level for each move.
* `post_move_analytics(board, ...)` returns cubeless probabilities, cubeless equity and cubeful equity for the player who just moved, before the opponent rolls.
* `cube_action(board, ...)` returns the optimal cube action, no-double, double/take and double/pass equities, and cubeless probabilities and equity for the player on roll.
* Game plan classification identifies both players' game plans.
* Game utilities (flip a board, etc).

The production model is Stage 13 (`stage13`, `PRODUCTION_MODEL` in `python/bgsage/weights.py`), a direct cubeful engine: it values cubeful equity itself, so it takes no cube vig (`cube_vig` must be `None` or `"direct"`) and does not support `cubeful=False`. [Stage 13 interface](python/bgsage/direct_cubeful.py)

S11 accepts `cube_vig="branch_net"` (default), `"ridge"`, or `"janowski"` on the analyzer and batch APIs. Older models use Janowski. The branch network prices no double and an accepted double separately. In unlimited play it adjusts for the Jacoby and beaver settings. In match play a small network estimates the 21-roll correction using the current board, score and cube state. Pass `max_cube_value` to price the remaining cube turns under a finite cap in either setting. [Algorithm, parameters and benchmark](CUBE_VIG.md)

### Gammonless unlimited play with Stage 13 or Stage 14

Pass `gammonless=True` on an analysis call. A win pays one current cube even
after a take, redouble or beaver. A pass pays the pre-offer cube. Jacoby has
no effect. Set `beaver` explicitly to select the response rules.

```python
from bgsage import BgBotAnalyzer, STARTING_BOARD, GameConfig, flip_board, simulate_game

sage = BgBotAnalyzer(eval_level="2ply")
rules = dict(gammonless=True, beaver=False)
plays = sage.checker_play(STARTING_BOARD, 6, 4, **rules)
cube = sage.cube_action(flip_board(plays.moves[0].board), **rules)
game = simulate_game(config=GameConfig(**rules), seed=42)
```

To play both sides with the experimental model, use the Stage 14 build
described below and pass the analyzers to the simulator explicitly.

```python
from bgsage import WeightConfig

sage14 = BgBotAnalyzer(weights=WeightConfig.from_model("stage14"), eval_level="2ply")
move = sage14.checker_play(STARTING_BOARD, 6, 4, **rules).moves[0]
game = simulate_game(config=GameConfig(**rules), players=(sage14, sage14), seed=42)
```

The same options apply to post-move analysis, rollouts, recorded paths, luck
and batch calls. A batch position can override the batch defaults. The public
Python API rejects gammonless match play and other stages. The default remains
regular scoring. Use the result's `cubeless_equity` for the rule-aware value.
`probs` still describes physical finishes and `probs.equity` uses the ordinary
multiplier formula. The 78 settlement probabilities count all bearoffs as singles.
See the [gammonless evaluation and validation report](experiments/gammonless/README.md).

### Experimental Stage 14

Stage 14 (`stage14`, formerly Swift) pairs the Stage 13 evaluator with
three small networks trained on unlimited checker play. Two of them pick
the moves worth a full evaluation, in unlimited and match play, at every
level and inside rollouts. The third adjusts close 1P plays in unlimited
games. Use a source build or build an opt-in wheel with
`python -m pip wheel . --no-deps --config-settings "cmake.define.BGSAGE_INCLUDE_STAGE14=ON"`.
Standard wheels include only Stage 13 weights.

```python
from bgsage import BgBotAnalyzer, DirectCubefulAnalyzer, STARTING_BOARD, WeightConfig

player = DirectCubefulAnalyzer(model="stage14", eval_level="1ply")
choice = player.choose_move(STARTING_BOARD, 3, 1)
analyzer = BgBotAnalyzer(weights=WeightConfig.from_model("stage14"), eval_level="3ply")
cube = analyzer.cube_action(STARTING_BOARD)
```

The first network reads every move and the second reads the close ones.
A move goes on to the Stage 13 evaluator when it is near the best one in any
cube state it will be valued in. The cut-offs are wider in match play, in
backgames and at match scores where gammons are worth much more or less than
usual. PubEval orders the moves in races. Searches therefore differ slightly
from Stage 13's in both kinds of play. The cut-offs are in
[stage14.h](cpp/include/bgbot/stage14.h).

At 1P, Stage 14's `choose_move` shortlists up to 8 contact plays in unlimited
games and up to 16 elsewhere.
`checker_play` scores all legal plays and can find a move outside that
shortlist. At 2P both calls use the same search. To reproduce a game
played using full rankings, pass `GameConfig(fast_selector=False)` to
`simulate_game` or use `--no-fast-selector` in `bgsage.h2h`. The close-play adjustment
affects ordinary 1P equities only. Gammonless search uses the Stage 13
win-only readout and screens candidates with zero gammon prices. Both
modes use the Stage 13 outcome probabilities. See [network design](experiments/swift/NOTES.md) and
[full benchmark results](experiments/swift/FULL.md).

## Benchmarking multi-ply and truncated-rollout analytics

The timing runner measures 100 checker calls, 100 cube calls and 100 post-move calls. Each 100-position set is split evenly between unlimited play and five-point matches, with 20 positions per game plan. The cube and post-move calls use the same physical positions from opposite players' perspectives. The runner saves every returned field and reports timings by API, game plan and play format. [Positions and commands](data/multi_ply_benchmark/README.md)

The CPU benchmark compares the original engine, the preceding release and the current engine at 1P–4P and 1T–3T. It reports wall time and accuracy against the same full-game rollout references on Linux and Windows. [All-level results](data/multi_ply_benchmark/experiments/truncated_pass2/results.md) · [Truncated-rollout experiments and reproduction](data/multi_ply_benchmark/experiments/truncated_pass2/README.md)

On a 16-thread Linux Ryzen 7 9700X, full-game rollouts with 3P checker and cube decisions, variance reduction and 1,296 paths took 220.92 s across 15 public calls. The preceding engine took 262.00 s in the same run (1.19× speedup). The original control took 645.47 s on the same positions (2.92× cumulative). All checker rankings and cube recommendations agreed. [Full-rollout timings, inputs and complete outputs](data/multi_ply_benchmark/experiments/full_rollout_cpu/README.md)

The [third CPU search study](data/multi_ply_benchmark/experiments/search_pass3/README.md)
measures checker, cube and post-move latency against the preceding engine
and checks the values against full-game rollouts.
The [second CPU search study](data/multi_ply_benchmark/experiments/search_pass2/README.md)
includes timings from the original engine across evaluation levels. The [first 3P study](data/multi_ply_benchmark/experiments/README.md)
records the initial deterministic optimization and its full-game rollout comparisons.

The [1T, 2T and 3T timing study](data/multi_ply_benchmark/experiments/truncated_16t/README.md)
compares all three public truncated-rollout presets with the same fixed
positions and full-game references. It includes the full analytics for
every timed call, per-position wall times and rollout standard errors.

The [2T and 3T optimization study](data/multi_ply_benchmark/experiments/truncated_search/README.md)
profiles each trial phase and compares CPU implementations against the full-game references.

## How Does it Compare to XG?

We tested money games and match play against eXtreme Gammon (XG), another popular backgammon analysis application. In particular, we tested Open Sage's 3T evaluations (truncated rollouts) to XG Roller ++ (an equivalent truncated rollout). The two bots were very close, with some weak evidence that Sage 3T is a bit stronger.

Details of the tests, and instructions on how to replicate them, are in XG_COMPARISON.md

## License

Open Sage is released under the **Mozilla Public License 2.0** — see [LICENSE](LICENSE).

That covers everything in this repository, including the **trained model weights** in
`models/` and the bearoff database in `data/`. Those aren't source code, so to be
unambiguous: they are licensed on exactly the same terms as the code, and you are free to
use them in a commercial product.

In plain English:

* **You can use Open Sage in a commercial, closed-source product.** Import it, link it,
  bundle the weights, ship it. Your own code stays yours, under whatever license you choose.
* **If you modify a file that came from Open Sage and distribute it, publish that file's
  source** under the MPL, so the improvement comes back to everyone. Files *you* write remain
  entirely yours, even when they sit right alongside ours.
* **Private use carries no obligations at all.** Experiment, retrain, tinker — if you aren't
  distributing it, nothing is asked of you.

The MPL is file-level copyleft, so the obligation is narrow and predictable: it attaches only
to the files you changed, and never to the code you build around them. If you do improve the
engine or train better weights, a pull request is very welcome.
