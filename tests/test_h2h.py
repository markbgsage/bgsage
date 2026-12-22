"""Verify luck scoring, especially transitions that can change its expectation."""

from math import fsum, sqrt
from pathlib import Path
from random import Random
from statistics import covariance, variance
from types import SimpleNamespace

import pytest

from bgsage import BgBotAnalyzer, GameConfig, simulate_game, WeightConfig
from bgsage import h2h


class Reference:
    def __init__(self):
        self.calls = []

    def cube_action(self, board, **kwargs):
        self.calls.append(kwargs)
        scores = [{"die1": lo, "die2": hi, "cubeful_equity": board[0] + (lo + hi) / 10}
                  for lo, hi in sorted(h2h._ROLLS)]
        return SimpleNamespace(details={"nd": scores})


def test_opening_centers_both_openers_and_excludes_doubles(monkeypatch):
    # Deliberately asymmetric tables to check the joint mean and sign.
    monkeypatch.setattr(h2h, "STARTING_BOARD", [1])
    monkeypatch.setattr(h2h, "flip_board", lambda board: [10])
    table = h2h._LuckScorer(Reference(), GameConfig())._opening_table()
    assert len(table) == 30
    assert all(lo != hi for (_, (lo, hi)) in table)
    assert fsum(table.values()) == pytest.approx(0)
    assert table[1, (1, 2)] == pytest.approx(1.3 + 4.5)
    assert table[2, (1, 2)] == pytest.approx(-10.3 + 4.5)


def test_uses_post_take_cube_and_reference_roll_and_skips_cube_pass():
    reference = Reference()
    scorer = h2h._LuckScorer(reference, GameConfig(jacoby=False, max_cube_value=8))
    game = {"turns": [
        {"player": 1, "dice": [6, 1]},
        {"player": 2, "dice": [6, 6], "board": [0], "post_board": [1000],
         "cube_action": "double/take", "cube_value": 2, "cube_owner": "player",
         "checker_cube_value": 4, "checker_cube_owner": "opponent"},
        {"player": 1, "dice": None, "cube_action": "double/pass"},
    ]}
    # Opening roll contributes +0.7. B's 6-6 is +0.5 above the mean in
    # B's cube units, or -2 in A's points.
    assert scorer.score(game) == pytest.approx(-1.3)
    assert len(reference.calls) == 2
    assert reference.calls[-1] == dict(cube_value=4, cube_owner="opponent",
                                      jacoby=False, beaver=False, max_cube_value=8,
                                      incl_2ply_details=True)


def test_custom_start_centers_all_first_rolls_after_cube_decision():
    reference = Reference()
    board = [0, -2, -2, 0, 0, -1, 5, -1, 3, 0, 0, 0, -2,
             5, 0, 0, 0, -2, -1, -3, -1, 0, 0, 0, 2, 0]
    config = GameConfig(start_board=tuple(board), player_on_roll=2)
    scorer = h2h._LuckScorer(reference, config)
    turn = {"player": 2, "board": board, "cube_action": "double/take",
            "checker_cube_value": 2, "checker_cube_owner": "opponent"}
    values = [scorer.score({"turns": [dict(turn, dice=[a, b])]})
              for a in range(1, 7) for b in range(1, 7)]
    assert values[-1] == pytest.approx(-1.0)
    assert fsum(values) == pytest.approx(0)
    assert scorer.score({"turns": [dict(turn, dice=None, cube_action="double/pass")]}) == 0
    assert len(reference.calls) == 36
    assert all(call["cube_value"] == 2 and call["cube_owner"] == "opponent"
               for call in reference.calls)


def test_rejects_duplicate_meant_to_replace_a_roll():
    class IncompleteReference(Reference):
        def cube_action(self, board, **kwargs):
            result = super().cube_action(board, **kwargs)
            result.details["nd"][-1] = result.details["nd"][0]
            return result

    with pytest.raises(ValueError, match="complete.*21-roll"):
        h2h._LuckScorer(IncompleteReference(), GameConfig())._opening_table()


def test_native_dead_cube_reference_bearoff():
    board = [0] * 26
    board[6], board[24] = 1, -1
    native = BgBotAnalyzer(eval_level="2ply", parallel_threads=1)
    scorer = h2h._LuckScorer(native, GameConfig(max_cube_value=4))
    values = scorer._table(board, 4, "player")
    assert values[1, 1] == pytest.approx(-1)
    assert values[2, 2] == pytest.approx(1)
    assert fsum(value * (1 if lo == hi else 2) for (lo, hi), value in values.items()) / 36 == pytest.approx(0.5)


@pytest.mark.parametrize("jacoby,cube,owner,multiplier", [
    (True, 1, "centered", 1), (False, 1, "centered", 3), (True, 2, "player", 3),
])
def test_native_terminal_scoring(jacoby, cube, owner, multiplier):
    board = [0] * 26
    board[1], board[2] = 1, -15
    reference = BgBotAnalyzer(eval_level="2ply", parallel_threads=1)
    scorer = h2h._LuckScorer(reference, GameConfig(jacoby=jacoby))
    assert scorer._table(board, cube, owner)[1, 2] == pytest.approx(multiplier)


def test_one_point_backgammon_is_one_point_for_luck_and_settlement():
    board = [0] * 26
    board[1], board[2] = 1, -15
    config = GameConfig(start_board=tuple(board), match_length=1, is_crawford=True)
    runner = h2h._GameRunner("1ply", "1ply", config, 1.0)
    assert runner.scorer._table(board, 1, "centered")[1, 2] == pytest.approx(1)
    game = runner.play(42)
    assert game["win_type"] == "backgammon"
    assert game["raw_points"] == game["adjusted_points"] == 1


@pytest.mark.parametrize("first_roll", [None, (6, 2), (4, 4)])
@pytest.mark.parametrize("perspective,openers,rolls", [
    ("on_roll", [1, 2, 1, 2, 1], 2),
    ("off_roll", [2, 1, 2, 1, 2], 1),
])
def test_custom_start_places_the_supplied_player_in_the_correct_seat(first_roll, perspective, openers, rolls):
    board = [0] * 26
    board[18], board[24] = 2, -1
    args = dict(games=5, seed=42, workers=2, match_length=1, start_board=board,
                first_roll=first_roll)
    if perspective == "off_roll":
        args["start_board_perspective"] = perspective
    report = h2h.run_head_to_head(**args)
    assert report["rules"]["start_board"] == board
    assert report["rules"]["start_board_perspective"] == perspective
    assert [game["start_player"] for game in report["games"]] == openers
    # The opponent in the supplied board has one checker on its ace and wins
    # on its first turn, immediately or after the supplied player's first turn.
    assert all(game["rolls"] == rolls for game in report["games"])
    assert [game["raw_points"] for game in report["games"]] == [-1, 1, -1, 1, -1]
    assert report["summary"]["raw"]["mean_ppg"] == 0
    assert report["summary"]["win_rates"]["raw"] == {
        "player_a": 0.5, "player_b": 0.5, "player_a_ci95": [0.5, 0.5],
    }
    assert report["summary"]["opening_counts"] == {"player_a": openers.count(1), "player_b": openers.count(2)}
    for game in report["games"]:
        rng = Random(game["seed"])
        assert game["first_roll"] == (list(first_roll) if first_roll else
                                       [rng.randint(1, 6), rng.randint(1, 6)])
    if first_roll:
        assert all(game["luck_points"] == 0 for game in report["games"])


def test_forced_roll_only_skips_first_turn_luck():
    board = [0] * 26
    board[18], board[24] = 1, -1
    config = h2h._game_config(match_length=1, start_board=board, first_roll=(6, 2))
    scorer = h2h._LuckScorer(Reference(), config)
    turn = {"player": 1, "board": [0], "checker_cube_value": 1, "checker_cube_owner": "centered"}
    assert scorer.score({"turns": [dict(turn, dice=[6, 2]), dict(turn, dice=[6, 6])]}) == pytest.approx(0.5)
    assert len(scorer.reference.calls) == 1


@pytest.mark.parametrize("args,error", [
    (dict(match_length=-1), "match length"),
    (dict(match_length=100), "match length"),
    (dict(match_length=5, bot_b="gnubg", max_cube_value=4), "cube cap"),
    (dict(match_length=65, bot_b="gnubg"), "64 points"),
    (dict(match_length=5, bot_b="puretd"), "unlimited"),
    (dict(start_scores=(1, 0)), "start_scores"),
    (dict(match_length=5, start_scores=(5, 0)), "start_scores"),
    (dict(match_length=5, start_scores=(4, 2)), "Crawford"),
    (dict(match_length=5, start_scores=(4, 4), is_crawford=True), "Crawford"),
    (dict(match_length=5, start_scores=(3, 2), is_crawford=True), "Crawford"),
    (dict(match_length=5, first_roll=(6, 2)), "first_roll"),
])
def test_unsupported_match_mode_is_rejected(args, error):
    with pytest.raises(ValueError, match=error):
        h2h.run_head_to_head(**args)


@pytest.mark.parametrize("player", [1, 2])
@pytest.mark.parametrize("score1,score2,crawford,cube", [
    (0, 0, False, 1), (3, 1, False, 2), (1, 5, False, 4), (6, 4, True, 1), (6, 5, False, 1),
])
def test_match_luck_is_the_centered_change_in_match_winning_chance(player, score1, score2, crawford, cube):
    # Matches to 7. Luck must equal the direct MWC change, in result units of
    # -1 to +1 for player 1, whoever rolls and whatever a cube is worth here.
    reference = Reference()
    scorer = h2h._LuckScorer(reference, GameConfig(match_length=7, jacoby=False))
    aways = (7 - score1, 7 - score2) if player == 1 else (7 - score2, 7 - score1)
    turn = {"player": player, "board": [0], "checker_cube_value": cube, "checker_cube_owner": "opponent"}
    # Skip the opening turn, whose contest is checked separately.
    opening = {"player": 1, "dice": [6, 1]}
    game = {"start_scores": [score1, score2], "is_crawford": crawford}
    base = scorer.score({**game, "turns": [opening]})
    values = [scorer.score({**game, "turns": [opening, dict(turn, dice=[a, b])]}) - base
              for a in range(1, 7) for b in range(1, 7)]
    mwcs = [h2h.bgbot_cpp.eq2mwc((a + b) / 10, *aways, cube, crawford) for a in range(1, 7) for b in range(1, 7)]
    sign = 1 if player == 1 else -1
    assert values == pytest.approx([2 * sign * (mwc - fsum(mwcs) / 36) for mwc in mwcs], abs=1e-6)
    assert fsum(values) == pytest.approx(0, abs=1e-6)
    call = reference.calls[-1]
    assert (call["away1"], call["away2"], call["is_crawford"]) == (*aways, crawford)
    assert not call["jacoby"] and call["cube_value"] == cube


def test_match_openings_are_centered_separately_at_each_score():
    scorer = h2h._LuckScorer(BgBotAnalyzer(eval_level="2ply", parallel_threads=1),
                             GameConfig(match_length=5, jacoby=False))
    spreads = {}
    for scores, crawford in (((0, 0), False), ((3, 1), False), ((1, 3), False), ((4, 3), True), ((4, 4), False)):
        lucks = {(player, a, b): scorer.score({"start_scores": scores, "is_crawford": crawford,
                                               "turns": [{"player": player, "dice": [a, b]}]})
                 for player in (1, 2) for a in range(1, 7) for b in range(1, 7) if a != b}
        assert fsum(lucks.values()) == pytest.approx(0, abs=1e-6)
        spreads[scores] = max(lucks.values())
        if scores[0] == scores[1]:
            assert all(lucks[1, a, b] == pytest.approx(-lucks[2, a, b], abs=1e-6)
                       for a in range(1, 7) for b in range(1, 7) if a != b)
    assert len(scorer.openings) == 5
    # The same dice move the result further at double match point than at 0-0.
    assert spreads[4, 4] > 2 * spreads[0, 0]


@pytest.mark.parametrize("player", [1, 2])
@pytest.mark.parametrize("scores", [(0, 0), (0, 3), (4, 1)])
def test_exact_luck_removes_all_dice_variance_from_a_match_game(player, scores):
    # The roller bears off a checker from its six point with 27 of 36 rolls
    # and otherwise loses to a certain roll. The roller owns the cube at 2, so
    # the opponent can't double. Settling each game at its match-winning chance
    # minus luck gives the same value whichever way the dice fall.
    config = GameConfig(match_length=7, score1=scores[0], score2=scores[1], jacoby=False)
    scorer = h2h._LuckScorer(BgBotAnalyzer(eval_level="2ply", parallel_threads=1),
                             h2h.replace(config, start_board=tuple([0] * 6 + [1] + [0] * 17 + [-1, 0])))
    board = list(scorer.config.start_board)
    aways = (7 - scores[player - 1], 7 - scores[2 - player])
    results = []
    for dice in ([6, 1], [2, 1], [3, 3], [1, 1], [5, 4]):
        won = dice not in ([2, 1], [1, 1])
        turns = [{"player": player, "board": board, "dice": dice,
                  "checker_cube_value": 2, "checker_cube_owner": "player"}]
        luck = scorer.score({"start_scores": scores, "is_crawford": False, "turns": turns})
        end = 2 * h2h.bgbot_cpp.get_met_after(*aways, 2, won, False) - 1
        results.append((end if player == 1 else -end) - luck)
    assert results == pytest.approx([results[0]] * len(results), abs=1e-5)


def test_match_run_sums_game_luck_and_replays_the_simulated_match(monkeypatch):
    from bgsage import simulate_match

    monkeypatch.syspath_prepend(str(Path(h2h.bgbot_cpp.__file__).parent))
    args = dict(player_a="1P", player_b="2P", games=4, seed=7, match_length=5, beta=0.75)
    result = h2h.run_head_to_head(**args, workers=2)
    serial = h2h.run_head_to_head(**args, workers=1)
    assert result["rules"]["match_length"] == 5 and result["rules"]["start_scores"] == [0, 0]
    assert not result["rules"]["is_crawford"] and not result["rules"]["jacoby"]
    players = tuple(BgBotAnalyzer(eval_level=level, parallel_threads=1) for level in ("1ply", "2ply"))
    fields = ("seed", "raw_points", "luck_points", "adjusted_points", "games")
    for record, serial_record in zip(result["games"], serial["games"]):
        assert [record[key] for key in fields] == [serial_record[key] for key in fields]
        match = simulate_match(match_length=5, seed=record["seed"], players=players)
        assert record["final_scores"] == match["final_scores"] and max(record["final_scores"]) == 5
        assert record["raw_points"] == (1 if match["winner"] == 1 else -1)
        assert [game["start_scores"] for game in record["games"]] == [game["start_scores"] for game in match["games"]]
        assert record["luck_points"] == pytest.approx(fsum(game["luck_points"] for game in record["games"]))
        assert record["adjusted_points"] == pytest.approx(record["raw_points"] - 0.75 * record["luck_points"])
    rate = result["summary"]["win_rates"]["adjusted"]["player_a"]
    assert rate == pytest.approx((1 + result["summary"]["adjusted"]["mean_ppg"]) / 2)


# The supplied player has two checkers left on its 18 point. The opponent has
# one on its ace point, so the opponent wins this game on its first turn.
_LOST_BOARD = [0] * 18 + [2] + [0] * 5 + [-1, 0]


@pytest.mark.parametrize("perspective,first_roll", [("on_roll", (6, 2)), ("off_roll", None)])
@pytest.mark.parametrize("start_scores,crawford", [((3, 1), None), ((4, 3), False), ((2, 4), True)])
def test_match_can_start_from_a_score_board_and_roll(monkeypatch, start_scores, crawford, perspective, first_roll):
    monkeypatch.syspath_prepend(str(Path(h2h.bgbot_cpp.__file__).parent))
    report = h2h.run_head_to_head(player_a="1P", player_b="1P", games=4, seed=5, workers=2, match_length=5,
                                  start_scores=start_scores, is_crawford=crawford, start_board=_LOST_BOARD,
                                  first_roll=first_roll, start_board_perspective=perspective)
    rules = report["rules"]
    assert rules["start_scores"] == list(start_scores) and rules["is_crawford"] is bool(crawford)
    assert rules["start_board"] == _LOST_BOARD and rules["start_player_policy"] == "alternating"
    for index, match in enumerate(report["games"]):
        supplied = 1 + index % 2     # A takes the supplied side first, then B, and so on.
        scores = list(start_scores if supplied == 1 else reversed(start_scores))
        first, *later = match["games"]
        assert match["start_scores"] == first["start_scores"] == scores
        assert first["is_crawford"] is bool(crawford)
        assert match["start_player"] == (supplied if perspective == "on_roll" else 3 - supplied)
        assert first["winner"] == 3 - supplied
        # After the Crawford game the trailer risks nothing by doubling, so it doubles before
        # its winning roll. The leader passes, and the game ends one roll sooner for the same point.
        doubled_out = crawford is False
        assert first["termination"] == ("pass" if doubled_out else "bearoff")
        assert first["rolls"] == (2 if perspective == "on_roll" else 1) - doubled_out
        if first_roll:
            assert match["first_roll"] == list(first_roll)
        assert first["luck_points"] == pytest.approx(0, abs=1e-6)   # Every roll loses this game.
        scores[2 - supplied] += first["points_awarded"]
        if later:
            assert later[0]["start_scores"] == scores
        else:
            assert max(scores) == 5
        # The Crawford game is played once, and not again when it was already over.
        assert sum(game["is_crawford"] for game in match["games"]) <= (0 if crawford is False else 1)
        assert max(match["final_scores"]) == 5
        assert match["raw_points"] == (1 if match["final_scores"][0] == 5 else -1)
    assert report["summary"]["opening_counts"] == {"player_a": 2, "player_b": 2}


def test_uneven_start_score_alternates_between_the_players(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(h2h.bgbot_cpp.__file__).parent))
    args = dict(player_a="1P", player_b="1P", games=8, seed=3, workers=2, match_length=3, is_crawford=False)
    report = h2h.run_head_to_head(**args, start_scores=(2, 0))
    records = report["games"]
    assert [match["start_scores"] for match in records] == [[2, 0], [0, 2]] * 4
    assert report["rules"]["start_scores"] == [2, 0] and report["rules"]["start_scores_policy"] == "alternating"
    assert report["summary"]["first_score_counts"] == {"player_a": 4, "player_b": 4}
    # Leading and trailing matches are separate strata for the standard error.
    strata = [[match["adjusted_points"] for match in records[start::2]] for start in (0, 1)]
    assert report["summary"]["adjusted"]["se_ppg"] == pytest.approx(sqrt(sum(variance(s) / 4 for s in strata)) / 2)
    assert all(not game["is_crawford"] for match in records for game in match["games"])
    # An even score needs no alternation.
    even = h2h.run_head_to_head(**{**args, "is_crawford": None}, start_scores=(1, 1))
    assert "start_scores_policy" not in even["rules"] and "first_score_counts" not in even["summary"]


def test_forced_roll_requires_a_custom_board():
    with pytest.raises(ValueError, match="first_roll requires an explicit start_board"):
        h2h.run_head_to_head(match_length=1, first_roll=(6, 2))


def test_automatic_worker_count_respects_cpu_game_and_platform_limits(monkeypatch):
    monkeypatch.setattr(h2h, "_available_cpus", lambda: 96)
    monkeypatch.setattr(h2h, "sys", SimpleNamespace(platform="linux"))
    assert h2h._worker_count(None, 100) == 96
    assert h2h._worker_count(None, 24) == 24
    assert h2h._worker_count(4, 100) == 4
    monkeypatch.setattr(h2h, "sys", SimpleNamespace(platform="win32"))
    assert h2h._worker_count(None, 100) == 61


def test_explicit_single_thread_applies_to_multipy_and_rollout_prefilter(monkeypatch):
    create_multipy = h2h.bgbot_cpp.create_multipy
    requests = []

    def capture_threads(*args, **kwargs):
        requests.append(kwargs["parallel_threads"])
        return create_multipy(*args, **kwargs)

    monkeypatch.setattr(h2h.bgbot_cpp, "create_multipy", capture_threads)
    BgBotAnalyzer(weights=WeightConfig.from_model("stage12"), eval_level="2ply", parallel_threads=1)
    BgBotAnalyzer(weights=WeightConfig.from_model("stage12"), eval_level="truncated2", parallel_threads=1)
    assert requests == [1, 1]


@pytest.mark.parametrize("match_length", [0, 1])
def test_run_keeps_simulation_payoffs_and_reports_paired_sample_se(monkeypatch, match_length):
    # Some legacy tests prepend their own build path during collection.
    # Spawned workers should use the same native build this process loaded.
    monkeypatch.syspath_prepend(str(Path(h2h.bgbot_cpp.__file__).parent))
    beta = 0.75
    args = dict(player_a="1P", player_b="2ply", games=6, seed=19, beta=beta,
                match_length=match_length)
    result = h2h.run_head_to_head(**args, workers=2)
    serial = h2h.run_head_to_head(**args, workers=1)
    assert result["player_a"]["eval_level"] == "1ply"
    assert result["player_b"]["eval_level"] == "2ply"
    config = GameConfig(match_length=match_length, is_crawford=bool(match_length))
    if match_length:
        assert result["rules"]["match_length"] == 1
        assert result["rules"]["start_scores"] == [0, 0]
        assert result["rules"]["is_crawford"] and not result["rules"]["jacoby"]
    records = result["games"]
    players = tuple(BgBotAnalyzer(eval_level=level, parallel_threads=1) for level in ("1ply", "2ply"))
    score_fields = ("seed", "raw_points", "luck_points", "adjusted_points")
    for record, serial_record in zip(records, serial["games"]):
        assert [record[key] for key in score_fields] == [serial_record[key] for key in score_fields]
        replay = simulate_game(seed=record["seed"], config=config, players=players)
        sign = 1 if replay["winner"] == 1 else -1
        assert record["raw_points"] == sign * (1 if match_length else replay["points"])
        if match_length:
            assert record["cube_at_end"] == 1 and record["termination"] == "bearoff"
        assert record["adjusted_points"] == pytest.approx(record["raw_points"] - beta * record["luck_points"])
    raw = [record["raw_points"] for record in records]
    luck = [record["luck_points"] for record in records]
    expected = sqrt((variance(raw) + beta**2 * variance(luck) - 2 * beta * covariance(raw, luck)) / len(raw))
    assert result["summary"]["adjusted"]["se_ppg"] == pytest.approx(expected)
    assert list(h2h._game_seeds(19, 7))[:6] == [record["seed"] for record in records]


def test_model_vs_model_head_to_head_replays_exact_models(monkeypatch):
    from bgsage.weights import WeightConfig

    monkeypatch.syspath_prepend(str(Path(h2h.bgbot_cpp.__file__).parent))
    args = dict(player_a="1P", model_a="stage12", player_b="1P", model_b="stage11r3",
                games=4, seed=20261209)
    result = h2h.run_head_to_head(**args, workers=2)
    serial = h2h.run_head_to_head(**args, workers=1)
    assert result["player_a"]["model"] == "stage12"
    assert result["player_b"]["model"] == "stage11r3"
    players = (
        BgBotAnalyzer(weights=WeightConfig.from_model("stage12"), eval_level="1ply", parallel_threads=1),
        BgBotAnalyzer(weights=WeightConfig.from_model("stage11r3"), eval_level="1ply", parallel_threads=1),
    )
    for rec, srec in zip(result["games"], serial["games"]):
        assert rec["raw_points"] == srec["raw_points"]
        assert rec["adjusted_points"] == srec["adjusted_points"]
        replay = simulate_game(seed=rec["seed"], config=GameConfig(), players=players)
        sign = 1 if replay["winner"] == 1 else -1
        assert rec["raw_points"] == sign * replay["points"]
