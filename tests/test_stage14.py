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
    for player, dt in [(old, .913355), (new, .914722)] * 2:
        action = player.cube_action(REDOUBLE, cube_value=2, cube_owner="player")
        assert action.should_double and action.should_take
        assert action.equity_dt == pytest.approx(dt, abs=2e-4)
    rules = dict(away1=5, away2=3)
    assert old.cube_action(CONTACT, **rules).equity_nd == new.cube_action(CONTACT, **rules).equity_nd
    assert [(m.board, m.equity) for m in old.checker_play(CONTACT, 3, 2, **rules)] == [
        (m.board, m.equity) for m in new.checker_play(CONTACT, 3, 2, **rules)]


def test_choice_and_complete_analysis():
    player = DirectCubefulAnalyzer(model="stage14", eval_level="1ply")
    plays = player.checker_play(STARTING_BOARD, 3, 3)
    assert len(plays) > 12
    assert player.choose_move(STARTING_BOARD, 3, 3) in [m.board for m in plays]
    assert all(m.equity_diff == pytest.approx(m.equity - plays[0].equity) for m in plays)
    blocked = [0, 14] + [0] * 17 + [-2] * 6 + [1]
    assert player.choose_move(blocked, 1, 2) is None
    with pytest.raises(ValueError):
        player.choose_move(STARTING_BOARD, 0, 6)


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
