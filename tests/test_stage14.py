# SPDX-License-Identifier: MPL-2.0
"""Stage 14 companion loading, isolated search and public API consistency."""
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "build")]

from bgsage import (
    BgBotAnalyzer, DirectCubefulAnalyzer, PRODUCTION_MODEL, STARTING_BOARD,
    WeightConfig, batch_checker_play, batch_cube_action, flip_board,
    is_direct_cubeful_model,
)
import bgbot_cpp

CONTACT = [0, -1, 0, 0, 3, -2, 3, 3, 2, 0, 2, 0, 0, 0, 0, 0, 2, -1, -1, -2, -2, -3, -2, 0, -1, 0]
REDOUBLE = flip_board([0, -3, 1, 9, -1, 2, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, -2, 0, -2, -2, -2, -2, 0, 1, 0, 0])


def test_model_files_and_bad_companion(tmp_path):
    assert PRODUCTION_MODEL == "stage13"
    assert is_direct_cubeful_model("stage14")
    config = WeightConfig.from_model("stage14")
    config.validate()
    assert config.plan_names == ("unified_dcfn", "stage14_search")
    base, search = config.weight_paths_list
    assert [base] == WeightConfig.from_model("stage13").weight_paths_list
    assert Path(search).name == "sl_s14_search.s14"
    bad = tmp_path / "bad.s14"
    bad.write_bytes(b"S14S")
    with pytest.raises(RuntimeError, match="Stage 14"):
        bgbot_cpp.DirectCubefulEngine(base, str(bad))
    bad.write_bytes(bytes(Path(search).stat().st_size))
    with pytest.raises(RuntimeError, match="S14S"):
        bgbot_cpp.DirectCubefulEngine(base, str(bad))


def test_models_can_alternate_without_cross_contamination():
    old, new = [DirectCubefulAnalyzer(model=m, eval_level="3ply", parallel_threads=1)
                for m in ("stage13", "stage14")]
    assert not old.engine.is_stage14() and new.engine.is_stage14()
    for player, dt in [(old, .913355), (new, .917296)] * 2:
        action = player.cube_action(REDOUBLE, cube_value=2, cube_owner="player")
        assert action.should_double and action.should_take
        assert action.equity_dt == pytest.approx(dt, abs=2e-4)
    # In match play the search nets only choose which moves Stage 13 looks at.
    rules = dict(away1=5, away2=3)
    assert old.cube_action(CONTACT, **rules).equity_nd == pytest.approx(
        new.cube_action(CONTACT, **rules).equity_nd, abs=.02)
    old, new = [DirectCubefulAnalyzer(model=m, eval_level="1ply") for m in ("stage13", "stage14")]
    assert [(m.board, m.equity) for m in old.checker_play(CONTACT, 3, 2, **rules)] == [
        (m.board, m.equity) for m in new.checker_play(CONTACT, 3, 2, **rules)]


@pytest.mark.parametrize("level", ["1ply", "2ply", "3ply", "truncated1", "rollout"])
@pytest.mark.parametrize("board,cube", [
    # The trailer after the Crawford game.
    ([0, -2, 0, 0, 0, 0, 5, 0, 4, 1, 0, 0, -4, 3, 0, 0, 0, -4, 0, -4, -1, 0, 0, 0, 2, 0],
     dict(cube_value=1, cube_owner="centered", away1=3, away2=1)),
    # Losing a 4-cube already costs the match, with neither player at match point.
    ([0, 1, 2, 3, 2, 2, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3, 1, -3, -2, -4, -3, 0],
     dict(cube_value=4, cube_owner="player", away1=5, away2=3)),
])
def test_doubles_when_a_loss_already_costs_the_match(level, board, cube):
    kwargs = {"n_trials": 36} if level == "rollout" else {}
    cd = BgBotAnalyzer(weights=WeightConfig.from_model("stage14"), eval_level=level,
                       parallel_threads=4, **kwargs).cube_action(board, **cube)
    assert cd.equity_nd <= cd.equity_dt < cd.equity_dp
    assert cd.should_double and cd.should_take


@pytest.mark.parametrize("level", ["1ply", "2ply", "3ply", "4ply", "truncated1", "rollout"])
def test_can_still_be_too_good_to_double_after_crawford(level):
    board = [4, 2, 2, 2, 3, 3, 3, 0, 0, 0, 0, 0, -5, -5, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0]
    kwargs = {"n_trials": 36} if level == "rollout" else {}
    cd = BgBotAnalyzer(weights=WeightConfig.from_model("stage14"), eval_level=level,
                       parallel_threads=4, **kwargs).cube_action(board, away1=2, away2=1)
    assert cd.equity_nd > 2.5 and not cd.should_double


@pytest.mark.parametrize("gammonless", [False, True])
def test_choice_and_complete_analysis(gammonless):
    player = DirectCubefulAnalyzer(model="stage14", eval_level="1ply")
    plays = player.checker_play(STARTING_BOARD, 3, 3, gammonless=gammonless)
    assert len(plays) > 12
    assert player.choose_move(STARTING_BOARD, 3, 3, gammonless=gammonless) in [m.board for m in plays]
    assert all(m.equity_diff == pytest.approx(m.equity - plays[0].equity) for m in plays)
    blocked = [0, 14] + [0] * 17 + [-2] * 6 + [1]
    assert player.choose_move(blocked, 1, 2, gammonless=gammonless) is None
    with pytest.raises(ValueError):
        player.choose_move(STARTING_BOARD, 0, 6)


def test_gammonless_choice_and_close_plays_use_win_only_equity():
    old, new = [DirectCubefulAnalyzer(model=m, eval_level="1ply") for m in ("stage13", "stage14")]
    args = STARTING_BOARD, 2, 1
    moves = new.checker_play(*args, gammonless=True)
    expected = old.checker_play(*args, gammonless=True)
    assert [m.board for m in moves] == [m.board for m in expected]
    assert [m.equity for m in moves] == pytest.approx([m.equity for m in expected], abs=2e-6)
    assert new.choose_move(*args, gammonless=True) == moves[0].board
    assert new.choose_move(*args) != moves[0].board


def test_unlimited_play_defaults_to_shortlist_and_preserves_full_ranking():
    from bgsage import GameConfig, possible_moves, simulate_game
    from bgsage.h2h import run_head_to_head

    # Seed 1527771642 reaches a 6-3 where the two selectors disagree.
    board = [0, 0, 0, 2, 0, 0, 4, 0, 2, 0, 0, 0, -3, 4, 0, 0, 0, -4, -3, -5, 1, 2, 0, 0, 0, 0]
    players = tuple(BgBotAnalyzer(weights=WeightConfig.from_model(m), parallel_threads=1)
                    for m in ("stage14", "stage13"))
    rules = dict(beaver=False, max_cube_value=1024)
    fast = players[0].choose_move(board, 6, 3, **rules)
    ranked = players[0].checker_play(board, 6, 3, **rules).moves
    assert sorted(m.board for m in ranked) == sorted(possible_moves(board, 6, 3))
    assert fast != ranked[0].board

    start = dict(start_board=tuple(board), first_roll=(6, 3))
    for options, selection, expected in [
        ({}, "choose_move", fast),
        ({"fast_selector": False}, "checker_play", ranked[0].board),
    ]:
        report = run_head_to_head(player_a="1P", player_b="1P", model_a="stage14", model_b="stage13",
                                  games=2, workers=1, **start, **options)
        assert report["player_a"]["checker_selection"] == report["player_b"]["checker_selection"] == selection
        record = report["games"][0]
        game = simulate_game(seed=record["seed"], config=GameConfig(**start, **options), players=players)
        assert game["turns"][0]["post_board"] == expected
        assert record["rolls"] == sum(t["dice"] is not None for t in game["turns"])
        assert record["termination"] == game["termination"]


@pytest.mark.parametrize("level", ["2ply", "truncated1"])
def test_gammonless_blends_before_selecting_beaver(level):
    # The shallow and deep estimates disagree on which response costs less.
    board = [0, 0, 0, 2, 1, 0, 3, 0, 2, 0, 1, 1, -2, 3, 0, -2, -1, -3, -2, -5, 0, 0, 0, 0, 1, 1]
    a = DirectCubefulAnalyzer(model="stage14", eval_level=level, n_trials=36, parallel_threads=1)
    rules = dict(gammonless=True, max_cube_value=4)
    choice = a.cube_action(board, beaver=True, incl_2ply_details=level == "2ply", **rules)
    take = a.cube_action(board, beaver=False, **rules)
    beaver = a.cube_action(board, cube_owner="opponent", cube_value=4, **rules)
    assert choice.is_beaver and choice.equity_dt < take.equity_dt
    assert choice.equity_dt == pytest.approx(4 * beaver.equity_nd, abs=2e-6)
    assert choice.outcomes_dt.cube_probs[:2] == (0, 0)
    if level == "truncated1":
        assert choice.equity_dt_se == pytest.approx(4 * beaver.equity_nd_se)
    else:
        avg = sum(r["cubeful_equity"] * (1 if r["die1"] == r["die2"] else 2)
                  for r in choice.details["dt"]) / 36
        assert avg == pytest.approx(choice.equity_dt, abs=2e-6)


@pytest.mark.parametrize("level", ["1ply", "2ply", "3ply"])
def test_batch_scalar_parity(level):
    config = WeightConfig.from_model("stage14")
    player = BgBotAnalyzer(weights=config, eval_level=level, parallel_threads=1)
    args = dict(weights=config, eval_level=level, n_threads=2)
    cube = player.cube_action(CONTACT)
    moves = player.checker_play(CONTACT, 3, 2).moves
    for result in batch_cube_action([dict(board=CONTACT)] * 3, **args):
        assert result.equity_nd == pytest.approx(cube.equity_nd, abs=2e-6)
        assert result.equity_dt == pytest.approx(cube.equity_dt, abs=2e-6)
        assert sum(result.outcomes_nd.probs78) == pytest.approx(1, abs=1e-5)
    for result in batch_checker_play([dict(board=CONTACT, die1=3, die2=2)] * 3, **args):
        assert [m.board for m in result.moves] == [m.board for m in moves]
        assert [m.equity for m in result.moves] == pytest.approx([m.equity for m in moves], abs=2e-6)
        assert sum(result.moves[0].outcomes.probs78) == pytest.approx(1, abs=1e-5)


@pytest.mark.parametrize("rules", [{}, {"max_cube_value": 64}, {"away1": 3, "away2": 5}])
def test_two_ply_details_include_shallow_contribution(rules):
    player = DirectCubefulAnalyzer(model="stage14", eval_level="2ply")
    action = player.cube_action(CONTACT, incl_2ply_details=True, **rules)
    fast = player.cube_action(CONTACT, **rules)
    for name in ("nd", "dt"):
        rows = action.details[name]
        assert len(rows) == 21
        avg = sum(r["cubeful_equity"] * (1 if r["die1"] == r["die2"] else 2)
                  for r in rows) / 36
        assert avg == pytest.approx(getattr(fast, "equity_" + name), abs=2e-6)
