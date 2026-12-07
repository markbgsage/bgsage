# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""S11 probability bounds must reach direct NN, search, and public 1P paths."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "build")]
if os.name == "nt" and os.environ.get("CUDA_PATH"):
    cuda_bin = Path(os.environ["CUDA_PATH"]) / "bin"
    _dll_dirs = [os.add_dll_directory(str(p)) for p in (cuda_bin, cuda_bin / "x64") if p.is_dir()]

import bgbot_cpp as native
from bgsage import (BgBotAnalyzer, WeightConfig, batch_checker_play, batch_cube_action,
                    batch_evaluate, batch_post_move_evaluate, flip_board, possible_moves)
from bgsage.weights import bearoff_db_path


# Large cube-vig test, game 1167 turn 83. The roller has borne off three,
# cannot finish now, and loses a single to two opposing checkers on the ace.
# The checker on point 15 keeps this board outside the bearoff DB.
LOSING_ROLLER = [0, 3, 2, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, -2, 0]
PREVIOUS_PARENT = [0, 2, 1, 0, 0, 1, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -2, -3, -2, -3, 0]
# Broken contact is unnecessary for the borne-off rule. Both sides are off
# the gammon here even though a checker remains on the bar.
CONTACT = [1, 3, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 0]


@pytest.fixture(scope="module")
def weights():
    return WeightConfig.from_model("stage11r")


def test_native_strategy_bounds_probabilities_and_equity(weights):
    strategy = native.create_strategy(weights.strategy_type, weights.weight_paths_list,
                                      weights.hidden_sizes_list)
    for board in (LOSING_ROLLER, flip_board(LOSING_ROLLER), CONTACT):
        value = strategy.evaluate_board(board, board)
        win, gw, bw, gl, bl = value["probs"]
        assert (gw, bw, gl, bl) == (0., 0., 0., 0.)
        assert value["equity"] == pytest.approx(2*win - 1, abs=1e-7)


def test_native_cubeless_candidate_selection_uses_bounded_equity(weights):
    # Every candidate still wins a single with network probability 1. Before
    # bounding, their impossible gammon probabilities assigned different ranks.
    search = native.create_multipy(weights.strategy_type, weights.weight_paths_list,
                                   weights.hidden_sizes_list, n_plies=1)
    moves = list(reversed(possible_moves(PREVIOUS_PARENT, 1, 2)))
    assert len(moves) == 5
    for move in moves:
        evaluation = search.evaluate_board(move, PREVIOUS_PARENT)
        assert evaluation["probs"] == [1., 0., 0., 0., 0.]
        assert evaluation["equity"] == 1.
    assert search.best_move_index(moves, PREVIOUS_PARENT) == 0


def test_first_bearoff_applies_to_individual_checker_candidates(weights):
    # The 4-2 can take the first man off on two of the legal plays. The same
    # parent selects the network for every candidate, but only those two
    # endpoints rule out losing a gammon.
    parent = [0, 1, 2, 2, 3, 3, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 0]
    args = dict(board=parent, die1=4, die2=2, cube_value=2, cube_owner="opponent")
    engine = BgBotAnalyzer(weights=weights, eval_level="1ply", bearoff_db=False)
    for plays in (engine.checker_play(**args), batch_checker_play([args], weights=weights)[0]):
        first_off = [m for m in plays.moves if sum(max(x, 0) for x in m.board) < 15]
        still_on = [m for m in plays.moves if m not in first_off]
        assert len(first_off) == 2 and still_on
        assert all(m.probs.gammon_loss == m.probs.backgammon_loss == 0 for m in first_off)
        assert all(m.probs.gammon_loss > .5 for m in still_on)
        assert all(m.cubeless_equity == pytest.approx(m.probs.equity, abs=1e-6) for m in plays.moves)


@pytest.mark.parametrize("mode", ["janowski", "ridge"])
def test_forced_single_across_pre_roll_post_move_and_checker_public_apis(weights, mode):
    kwargs = dict(weights=weights, cube_vig=mode)
    engine = BgBotAnalyzer(eval_level="1ply", **kwargs)
    post = flip_board(LOSING_ROLLER)
    owners = (("player","opponent"), ("opponent","player"))
    pre_inputs = [dict(board=LOSING_ROLLER, cube_owner=roller, cube_value=2) for roller, _ in owners]
    post_inputs = [dict(board=post, cube_owner=mover, cube_value=2) for _, mover in owners]
    for results in (
        [engine.cube_action(**r) for r in pre_inputs], batch_cube_action(pre_inputs, **kwargs),
        batch_evaluate(pre_inputs, **kwargs),
    ):
        for result in results:
            assert result.probs.to_list() == [0., 0., 0., 0., 0.]
            assert (result.cubeless_equity, result.equity_nd) == (-1., -1.)
            assert not result.should_double
    for result in [engine.post_move_analytics(**r) for r in post_inputs] + batch_post_move_evaluate(post_inputs, **kwargs):
        assert result.probs.to_list() == [1., 0., 0., 0., 0.]
        assert (result.cubeless_equity, result.cubeful_equity) == (1., 1.)

    pre = dict(board=PREVIOUS_PARENT, cube_owner="opponent", cube_value=2, die1=5, die2=6)
    for plays in (engine.checker_play(**pre), batch_checker_play([pre], **kwargs)[0]):
        assert len(plays.moves) == 1
        move = plays.moves[0]
        assert move.board == post
        assert move.probs.to_list() == [1., 0., 0., 0., 0.]
        assert (move.cubeless_equity, move.equity) == (1., 1.)


def test_race_allows_gammon_for_side_whose_opponent_has_none_off(weights):
    # Restore the roller's three borne-off men to point 15. A gammon loss
    # is possible, but a backgammon loss is impossible in this physical race.
    vulnerable = LOSING_ROLLER.copy()
    vulnerable[15] += 3
    engine = BgBotAnalyzer(weights=weights, eval_level="1ply")
    loser = engine.cube_action(vulnerable, 2, "player")
    winner = engine.post_move_analytics(flip_board(vulnerable), "opponent", 2)
    assert loser.probs.gammon_loss > .5
    assert winner.probs.gammon_win == pytest.approx(loser.probs.gammon_loss)
    assert (loser.probs.gammon_win, winner.probs.gammon_loss) == (0., 0.)
    for result in (loser, winner):
        assert (result.probs.backgammon_win, result.probs.backgammon_loss) == (0., 0.)
        assert result.cubeless_equity == pytest.approx(result.probs.equity, abs=1e-7)


@pytest.mark.parametrize("roller,opponent,post_move", [
    ((0,0,0,0,2,0), (2,8,1,3,0,1), False),  # Before bounding, win = 1.000000119.
    ((6,0,0,6,0,3), (0,1,2,0,0,1), True),   # Before bounding, win = -0.000000113.
])
def test_quantized_bearoff_lookup_stays_in_probability_range(roller, opponent, post_move):
    db = native.BearoffDB()
    assert db.load(bearoff_db_path())
    board = [0] * 26
    board[1:7] = roller
    board[19:25] = [-n for n in reversed(opponent)]
    assert db.is_bearoff(board)
    win, gw, bw, gl, bl = db.lookup_probs(board, post_move=post_move)
    assert 0 <= bw <= gw <= win <= 1
    assert 0 <= bl <= gl <= 1 - win


@pytest.mark.parametrize("loser_remaining, gammon", [(14, 0.), (15, 1.)])
def test_bearoff_terminal_payout_in_both_perspectives(loser_remaining, gammon):
    db = native.BearoffDB()
    assert db.load(bearoff_db_path())
    loss = [0] * 26
    loss[3] = loser_remaining
    win = flip_board(loss)
    assert db.is_bearoff(win) and db.is_bearoff(loss)
    for post_move in (False, True):
        assert db.lookup_probs(loss, post_move=post_move) == [0., 0., 0., gammon, 0.]
        assert db.lookup_probs(win, post_move=post_move) == [1., gammon, 0., 0., 0.]
