# Recorded game and match simulation

The public package exports `simulate_game`, `simulate_match`, `GameConfig`,
`SimulationCancelled` and `SimulationLimitExceeded`. The package contains the
implementation; no repository scripts, Sage Pro installation, account or network
are needed. Python orchestrates rules and records; the native engine generates
legal moves, detects game results, and evaluates decisions.

```python
import json
from bgsage import BgBotAnalyzer, GameConfig, simulate_game, simulate_match

players = (
    BgBotAnalyzer(eval_level="1ply", parallel_threads=1),
    BgBotAnalyzer(eval_level="2ply", parallel_threads=1),
)
game = simulate_game(seed=42, players=players)
match = simulate_match(match_length=5, seed=42, players=players)
with open("match.json", "w", encoding="utf-8") as f:
    json.dump(match, f)
```

For a custom category, pass a validated pre-roll board through
`GameConfig(start_board=tuple(board), player_on_roll=1, cube_value=2,
cube_owner="player", jacoby=False)`. Boards are mover-relative, with positive
points for the mover, negative for the opponent, nonnegative bars at 25 and 0.
The initial mover is player 1 or 2; cube ownership is relative to that mover.
Explicit boards use ordinary dice, including doubles, on their first turn.
Use `first_roll=(6, 2)` with an explicit board to fix those first dice.
`start_board=None` invokes the standard opening contest: reroll ties, winner
plays both dice, and no opening cube offer. It ignores `player_on_roll`.

Unlimited games default to Jacoby and a maximum cube of 1024. Jacoby suppresses
gammons/backgammons only while the cube remains centered. Pass awards the cube
before doubling; taking doubles the cube and gives ownership to the taker.
Only the owner or either player with a centered cube can offer a double.

Unlimited games default to `choose_move` for policies that provide it.
Stage 14 can shortlist contact moves at 1P, so its choice can differ from
the top move in a full ranking. To replay the earlier selection policy,
use `GameConfig(fast_selector=False)`. Matches always use score-aware
`checker_play`. Neither setting changes cube decisions.

Matches use score-aware evaluations, disable Jacoby, apply Crawford
once (including the one-point match), and resume doubling after Crawford.
Scores cap at the match target, while each game retains raw `points` separately
from `points_awarded`. Policies are asked about the cube only when doubling can
matter at the score. A dead cube leaves the turn's `cube_action` as `None`.

Matches start at 0-0 by default. To start in the middle, describe the first
game with `config`: the match length and score, and optionally a board, its
first dice and the cube.

```python
match = simulate_match(seed=42, players=players, config=GameConfig(
    match_length=7, score1=4, score2=2, start_board=tuple(board), first_roll=(3, 1)))
```

`score1` and `score2` belong to players 1 and 2, whoever is on roll. Set
`is_crawford=True` if the first game is the Crawford game. Otherwise a start
with a player at match point is post-Crawford.

For Stage 13 or Stage 14 unlimited games, `GameConfig(gammonless=True)` ignores Jacoby
and records every win as a single at the final cube. Use `beaver=True` to
allow a taker to retain the cube and immediately raise the stake to four
times the original cube, subject to the cap. This records `double/beaver`.
Beavers default to off in simulations. Both settings require unlimited play.
Raccoons, resignations and automatic opening doubles are unsupported.
The default complete-match budget is 10,000 recorded turns across all games;
`max_total_turns` can change it within a bounded range. This limits transcript
memory as well as computation. Games also have individual `max_turns` limits.
Policies receive the configured beaver flag and, when enabled, `gammonless=True`.
A turn limit raises `SimulationLimitExceeded`,
without inventing a winner. Caller cancellation raises `SimulationCancelled`;
provide a `cancel` callback to check between decisions. A native evaluation
already in progress must finish before cancellation takes effect.

Results are versioned JSON-compatible dictionaries. Game `turns` retain every
decision's pre-roll board, player, cube and away/Crawford context, cube action,
dice, post-move board and checker-time cube state. Cube context before a double
and checker context after a take are intentionally separate. A pass has no dice
or checker play. Boards remain in that turn's mover perspective; player IDs
remain absolute throughout. Match games contain start and end scores and their
individual replay seeds. Analyze recorded positions separately when reference
analytics, alternative moves, rollout standard errors or PR are needed.

The random generator is isolated per game; a match derives a deterministic
seed for each game. Save seeds, policy settings, model/engine build and rules.
Reproducibility holds within the same engine build and deterministic policies,
not across model upgrades, platforms or floating-point compiler changes. An
external policy is responsible for its own randomness. A seed alone is not
independent validation evidence; split research by complete games or matches.

For bespoke strategies, pass two objects implementing `checker_play` and
`cube_action` with the `BgBotAnalyzer` signatures. An optional `choose_move`
receives the board, dice, checker-time cube value and owner, Jacoby, beaver,
cube cap and gammonless settings. It returns one legal board or `None` if
the roll cannot be played. Both selection paths verify native legality.
Cube responses are
queried from the responder's policy with the **doubler's perspective**, because
the public cube API's `should_take` describes the opponent's action. Do not flip
that board before returning `should_take`. The API never runs arbitrary code
received over a network. For batches, use processes and independent seeds;
avoid sharing mutable analyzers concurrently. In Sage Pro use Research's paced
worker jobs rather than running large batches inside the API process.
