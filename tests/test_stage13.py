# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Tests for experimental Stage 13 (Pure-Neural Direct Cubeful Engine, 78-way 1..32+ outcomes)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "build")]
if os.name == "nt" and os.environ.get("CUDA_PATH"):
    _dll_paths = [
        os.add_dll_directory(str(p))
        for p in (
            Path(os.environ["CUDA_PATH"]) / "bin",
            Path(os.environ["CUDA_PATH"]) / "bin" / "x64",
        )
        if p.is_dir()
    ]

from bgsage import (
    CUBE_LABELS,
    MODELS,
    PRODUCTION_MODEL,
    STARTING_BOARD,
    BgBotAnalyzer,
    DirectCubefulAnalyzer,
    IntuitiveCubefulAnalytics,
    Probabilities,
    WeightConfig,
    WeightConfigPair,
    batch_checker_play,
    batch_cube_action,
    batch_evaluate,
    batch_post_move_evaluate,
    flip_board,
    is_direct_cubeful_model,
    simulate_game,
    simulate_match,
)
from bgsage.h2h import run_head_to_head

CONTACT = [0, -1, 0, 0, 3, -2, 3, 3, 2, 0, 2, 0, 0, 0, 0, 0, 2, -1, -1, -2, -2, -3, -2, 0, -1, 0]
RACE = [0, 6, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, -2, 0, -2, 0, 0, 0, -1, -5, -5, 0, 0, 0, 0, 0]
SNAKE = [0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 2, 3, 3, 2, 2, 1, -7, -7, 0]
BEAROFF = [0, 1, 0, 2, 3, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -6, -3, -2, -2, 0, 0, 0]


def _assert_valid_outcomes78(out: IntuitiveCubefulAnalytics) -> None:
    assert isinstance(out, IntuitiveCubefulAnalytics)
    assert len(out.probs78) == 78
    assert len(out.probs14) == 14
    assert len(out.cube_probs) == 6
    assert tuple(out.by_cube.keys()) == CUBE_LABELS
    assert all(p >= -1e-6 for p in out.probs78)
    assert sum(out.probs78) == pytest.approx(1.0, abs=1e-4)
    assert sum(out.probs14) == pytest.approx(1.0, abs=1e-4)
    assert sum(out.cube_probs) == pytest.approx(1.0, abs=1e-4)
    assert out.win + out.loss == pytest.approx(1.0, abs=1e-4)
    assert (
        out.win_by_pass + out.single_win + out.gammon_only_win + out.bg_win
    ) == pytest.approx(out.win, abs=1e-4)
    assert (
        out.loss_by_pass + out.single_loss + out.gammon_only_loss + out.bg_loss
    ) == pytest.approx(out.loss, abs=1e-4)
    assert out.gammon_win == pytest.approx(out.gammon_only_win + out.bg_win, abs=1e-5)
    assert out.gammon_loss == pytest.approx(out.gammon_only_loss + out.bg_loss, abs=1e-5)
    assert (
        out.final_owner_centered + out.final_owner_player + out.final_owner_opponent
    ) == pytest.approx(1.0, abs=1e-4)
    assert out.expected_final_cube >= float(min(out.start_cube, 32)) - 1e-4
    summary = out.format_summary()
    assert "Settled Cube" in summary


def _assert_valid_probs5(p: Probabilities | None, cl_eq: float | None, *, is_match: bool = False) -> None:
    assert isinstance(p, Probabilities)
    assert cl_eq is not None
    assert 0.0 <= p.win <= 1.0
    assert 0.0 <= p.backgammon_win <= p.gammon_win <= p.win + 1e-6
    assert 0.0 <= p.backgammon_loss <= p.gammon_loss <= (1.0 - p.win) + 1e-6
    if not is_match:
        assert cl_eq == pytest.approx(p.equity, abs=1e-5)
    else:
        assert -4.0 <= cl_eq <= 4.0


@pytest.mark.parametrize("env, requested, expected", [
    (None, 0, 8), ("3", 0, 3), ("3", 1, 1), ("3", 5, 5),
    ("0", 0, 1), ("invalid", 0, 1),
])
def test_stage13_rollout_thread_budget(monkeypatch, env, requested, expected):
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    if env is None:
        monkeypatch.delenv("BGBOT_MULTIPLY_THREADS", raising=False)
    else:
        monkeypatch.setenv("BGBOT_MULTIPLY_THREADS", env)
    analyzer = BgBotAnalyzer(eval_level="truncated2", parallel_threads=requested)
    assert analyzer._direct_analyzer._threads == expected


def test_stage13_is_production_default():
    assert PRODUCTION_MODEL == "stage13"
    assert "stage13" in MODELS
    assert is_direct_cubeful_model("stage13") is True
    assert is_direct_cubeful_model("stage12") is False

    w = WeightConfig.from_model("stage13")
    assert isinstance(w, WeightConfigPair)
    w.validate()
    assert w.strategy_type == "direct_cubeful"
    assert w.plan_names == ("unified_dcfn",)
    assert len(w.weight_paths_list) == 1
    assert w.hidden_sizes_list == [160]
    total_bytes = sum(Path(p).stat().st_size for p in w.weight_paths_list)
    assert 2_000_000 < total_bytes < 25_000_000


def test_stage13_invariants_direct_cubeful_readout_probs_no_bearoff_db_and_direct_parity():
    w13 = WeightConfig.from_model("stage13")

    with pytest.raises(ValueError, match="cubeful=False"):
        BgBotAnalyzer(weights=w13, cubeful=False)

    with pytest.raises(ValueError, match="cube_vig"):
        BgBotAnalyzer(weights=w13, cube_vig="janowski")

    az = BgBotAnalyzer(weights=w13, eval_level="1ply")
    daz = DirectCubefulAnalyzer(eval_level="1ply")

    assert az._bearoff_db is None
    assert az.epc(BEAROFF) is not None
    assert BgBotAnalyzer(weights=w13, bearoff_db=False).epc(BEAROFF) is None
    assert az.cube_vig == "direct"

    for b in (STARTING_BOARD, CONTACT, RACE, SNAKE, BEAROFF):
        ca = az.cube_action(b)
        dca = daz.cube_action(b)
        _assert_valid_probs5(ca.probs, ca.cubeless_equity)
        _assert_valid_probs5(dca.probs, dca.cubeless_equity)
        assert ca.probs.to_list() == pytest.approx(dca.probs.to_list(), abs=1e-6)
        assert ca.cubeless_equity == pytest.approx(dca.cubeless_equity, abs=1e-6)
        if b is BEAROFF:
            assert ca.probs.backgammon_win == 0.0
            assert ca.probs.backgammon_loss == 0.0
        assert ca.equity_nd == pytest.approx(dca.equity_nd, abs=1e-6)
        assert ca.equity_dt == pytest.approx(dca.equity_dt, abs=1e-6)
        assert ca.optimal_equity == pytest.approx(dca.optimal_equity, abs=1e-6)
        _assert_valid_outcomes78(ca.outcomes_nd)
        _assert_valid_outcomes78(ca.outcomes_dt)
        _assert_valid_outcomes78(ca.outcomes_optimal)

        chk = az.checker_play(b, 5, 3, include_game_plans=True)
        dchk = daz.checker_play(b, 5, 3)
        assert len(chk.moves) == len(dchk)
        for m, dm in zip(chk.moves, dchk):
            _assert_valid_probs5(m.probs, m.cubeless_equity)
            _assert_valid_probs5(dm.probs, dm.cubeless_equity)
            assert m.probs.to_list() == pytest.approx(dm.probs.to_list(), abs=1e-6)
            assert m.cubeless_equity == pytest.approx(dm.cubeless_equity, abs=1e-6)
            assert m.player_game_plan is not None
            assert m.opponent_game_plan is not None
            assert m.equity == pytest.approx(dm.equity, abs=1e-6)
            _assert_valid_outcomes78(m.outcomes)


@pytest.mark.parametrize(
    "rules",
    [
        dict(),
        dict(jacoby=False, beaver=False),
        dict(cube_value=2, cube_owner="player"),
        dict(cube_value=2, cube_owner="opponent", max_cube_value=4),
        dict(away1=1, away2=3, is_crawford=True),
        dict(away1=2, away2=4, cube_value=1, cube_owner="centered"),
        dict(away1=5, away2=3, cube_value=2, cube_owner="player"),
        dict(away1=3, away2=7, cube_value=2, cube_owner="opponent", max_cube_value=4),
        dict(away1=28, away2=26, cube_value=1, cube_owner="centered"),
    ],
)
@pytest.mark.parametrize("board", [STARTING_BOARD, CONTACT, RACE, SNAKE, BEAROFF])
def test_stage13_1ply_scalar_batch_and_post_move_parity(board, rules):
    w13 = WeightConfig.from_model("stage13")
    az = BgBotAnalyzer(weights=w13, eval_level="1ply")
    batch_kw = {k: rules[k] for k in ("jacoby", "beaver") if k in rules}
    pos_rules = {k: v for k, v in rules.items() if k not in ("jacoby", "beaver")}

    is_match = rules.get("away1", 0) > 0 or rules.get("away2", 0) > 0
    ca = az.cube_action(board, **rules)
    bca = batch_cube_action([dict(board=list(board), **pos_rules)], weights=w13, **batch_kw)[0]
    _assert_valid_probs5(ca.probs, ca.cubeless_equity, is_match=is_match)
    _assert_valid_probs5(bca.probs, bca.cubeless_equity, is_match=is_match)
    assert ca.probs.to_list() == pytest.approx(bca.probs.to_list(), abs=2e-6)
    assert ca.cubeless_equity == pytest.approx(bca.cubeless_equity, abs=2e-6)
    assert ca.optimal_action == bca.optimal_action
    assert ca.equity_nd == pytest.approx(bca.equity_nd, abs=2e-6)
    assert ca.equity_dt == pytest.approx(bca.equity_dt, abs=2e-6)
    assert ca.optimal_equity == pytest.approx(bca.optimal_equity, abs=2e-6)
    assert ca.outcomes_optimal.probs78 == pytest.approx(bca.outcomes_optimal.probs78, abs=2e-6)

    ev = batch_evaluate([dict(board=list(board), **pos_rules)], weights=w13, **batch_kw)[0]
    _assert_valid_probs5(ev.probs, ev.cubeless_equity, is_match=is_match)
    assert ev.probs.to_list() == pytest.approx(ca.probs.to_list(), abs=2e-6)
    assert ev.cubeless_equity == pytest.approx(ca.cubeless_equity, abs=2e-6)
    assert ev.cubeful_equity == pytest.approx(ca.equity_nd, abs=2e-6)
    _assert_valid_outcomes78(ev.outcomes_optimal)

    flipped_owner = {"centered": "centered", "player": "opponent", "opponent": "player"}[
        rules.get("cube_owner", "centered")
    ]
    post_rules = dict(rules)
    post_rules["cube_owner"] = flipped_owner
    if "away1" in post_rules:
        post_rules["away1"], post_rules["away2"] = rules["away2"], rules["away1"]
    post_pos_rules = {k: v for k, v in post_rules.items() if k not in ("jacoby", "beaver")}

    pm = az.post_move_analytics(flip_board(list(board)), **post_rules)
    bpm = batch_post_move_evaluate(
        [dict(board=flip_board(list(board)), **post_pos_rules)], weights=w13, **batch_kw
    )[0]
    _assert_valid_probs5(pm.probs, pm.cubeless_equity, is_match=is_match)
    _assert_valid_probs5(bpm.probs, bpm.cubeless_equity, is_match=is_match)
    assert pm.probs.to_list() == pytest.approx(bpm.probs.to_list(), abs=2e-6)
    assert pm.cubeless_equity == pytest.approx(-ca.cubeless_equity, abs=2e-5)
    assert bpm.cubeless_equity == pytest.approx(pm.cubeless_equity, abs=2e-6)
    assert pm.cubeful_equity == pytest.approx(-ca.optimal_equity, abs=2e-6)
    assert bpm.cubeful_equity == pytest.approx(pm.cubeful_equity, abs=2e-6)
    assert pm.outcomes.probs78 == pytest.approx(
        ca.outcomes_optimal.flip_perspective().probs78, abs=2e-6
    )
    assert bpm.outcomes.probs78 == pytest.approx(pm.outcomes.probs78, abs=2e-6)

    chk = az.checker_play(board, 3, 1, **rules)
    bchk = batch_checker_play(
        [dict(board=list(board), die1=3, die2=1, **pos_rules)], weights=w13, **batch_kw
    )[0]
    assert len(chk.moves) == len(bchk.moves)
    if chk.moves:
        assert chk.moves[0].board == bchk.moves[0].board
        for m_s, m_b in zip(chk.moves, bchk.moves):
            _assert_valid_probs5(m_s.probs, m_s.cubeless_equity, is_match=is_match)
            _assert_valid_probs5(m_b.probs, m_b.cubeless_equity, is_match=is_match)
            assert m_s.probs.to_list() == pytest.approx(m_b.probs.to_list(), abs=1e-5)
            assert m_s.cubeless_equity == pytest.approx(m_b.cubeless_equity, abs=1e-5)
            assert m_s.equity == pytest.approx(m_b.equity, abs=1e-5)
            assert m_s.outcomes.probs78 == pytest.approx(m_b.outcomes.probs78, abs=1e-5)


def test_stage13_structural_cube_state_masks_out_to_32():
    w13 = WeightConfig.from_model("stage13")
    az = BgBotAnalyzer(weights=w13, eval_level="1ply")

    # 1. Jacoby centered 1-cube: unturned 1-cube gammon/BG buckets must be strictly 0
    ca_jac = az.cube_action(CONTACT, cube_value=1, cube_owner="centered", jacoby=True, beaver=True)
    p78_jac = ca_jac.outcomes_nd.probs78
    assert p78_jac[2] == 0.0 and p78_jac[3] == 0.0
    assert p78_jac[6] == 0.0 and p78_jac[7] == 0.0

    # 2. Capped cube max_cube_value=4: settled cubes 8, 16, 32+ must be strictly 0
    ca_cap = az.cube_action(CONTACT, cube_value=1, cube_owner="centered", max_cube_value=4)
    for high_lbl in ("8", "16", "32+"):
        assert ca_cap.outcomes_optimal.by_cube[high_lbl].prob == 0.0

    # 3. Crawford game: cube stays strictly at 1, zero passes
    ca_craw = az.cube_action(CONTACT, away1=1, away2=3, is_crawford=True)
    assert ca_craw.outcomes_optimal.by_cube["1"].prob == pytest.approx(1.0, abs=1e-6)
    assert ca_craw.outcomes_optimal.settled_by_pass == 0.0

    # 4. Player owns 2-cube with beaver=False: cube=1 impossible, alternating cube ownership
    ca_alt = az.cube_action(CONTACT, cube_value=2, cube_owner="player", beaver=False)
    out_nd = ca_alt.outcomes_nd
    assert out_nd.by_cube["1"].prob == 0.0
    assert out_nd.by_cube["2"].owner_opponent == 0.0
    assert out_nd.by_cube["4"].owner_player == 0.0
    assert out_nd.by_cube["8"].owner_opponent == 0.0


@pytest.mark.parametrize("level", ["2ply", "3ply", "4ply", "truncated1", "rollout"])
def test_stage13_multipy_rollout_and_force_boards(level):
    w13 = WeightConfig.from_model("stage13")
    extra_kw = dict(n_trials=36, truncation_depth=5) if level == "rollout" else {}
    az = BgBotAnalyzer(weights=w13, eval_level=level, parallel_threads=4, **extra_kw)

    ca = az.cube_action(SNAKE, away1=3, away2=5)
    assert -3.0 <= ca.optimal_equity <= 3.0
    _assert_valid_probs5(ca.probs, ca.cubeless_equity, is_match=True)
    _assert_valid_outcomes78(ca.outcomes_optimal)
    if level in ("truncated1", "rollout"):
        assert ca.eval_level == "Rollout"
        assert ca.equity_nd_se is not None
    else:
        assert ca.eval_level == f"{level[0]}-ply"

    # Force the worst 1-ply candidate so force_boards promotion is exercised
    az1 = BgBotAnalyzer(weights=w13, eval_level="1ply")
    mvs1 = az1.checker_play(CONTACT, 4, 2).moves
    worst_board = mvs1[-1].board
    chk = az.checker_play(CONTACT, 4, 2, force_boards=[worst_board])
    assert len(chk.moves) == len(mvs1)
    forced_entry = next(m for m in chk.moves if m.board == worst_board)
    expected_lvl = "Rollout" if level in ("truncated1", "rollout") else f"{level[0]}-ply"
    assert forced_entry.eval_level == expected_lvl
    _assert_valid_probs5(forced_entry.probs, forced_entry.cubeless_equity, is_match=False)
    _assert_valid_outcomes78(forced_entry.outcomes)


def test_stage13_roll_luck_simulation_and_h2h_end_to_end():
    w13 = WeightConfig.from_model("stage13")
    az2 = BgBotAnalyzer(weights=w13, eval_level="2ply", parallel_threads=4)
    luck = az2.roll_luck(CONTACT, 6, 6)
    assert luck is not None
    assert len(luck.per_roll) == 21
    assert -3.0 <= luck.luck <= 3.0

    az1 = BgBotAnalyzer(weights=w13, eval_level="1ply")
    g_res = simulate_game(seed=101, players=(az1, az1))
    assert g_res["winner"] in (1, 2)
    assert g_res["points"] >= 1

    m_res = simulate_match(match_length=3, seed=202, players=(az1, az1))
    assert m_res["winner"] in (1, 2)
    assert max(m_res["final_scores"]) >= 3

    h2h_res = run_head_to_head(
        player_a="1P",
        player_b="1P",
        games=4,
        seed=77,
        workers=1,
        model_a="stage13",
        model_b="stage12",
        reference_model="stage13",
    )
    assert len(h2h_res["games"]) == 4
    assert "adjusted" in h2h_res["summary"]


def test_stage13_rollout_plies_follow_stage12_resolution():
    """Full-rollout checker/cube TrialEvalConfigs map onto Stage 13's in-trial depths
    by the Stage 12 engine's rules (build_rollout_strategies)."""
    import bgbot_cpp
    from bgsage.analyzer import _direct_rollout_plies

    T = bgbot_cpp.TrialEvalConfig
    # Checker and cube set (the app's full rollout): each keeps its own depth throughout.
    assert _direct_rollout_plies("rollout", 1, -1, -1, T(ply=3), None, T(ply=2), None) == dict(
        decision_ply=3, late_ply=3, truncation_ply=1, cube_ply=2, cube_late_ply=2)
    # Nothing set: everything follows decision_ply, then late_ply after late_threshold.
    assert _direct_rollout_plies("rollout", 3, 2, -1, None, None, None, None) == dict(
        decision_ply=3, late_ply=2, truncation_ply=3, cube_ply=3, cube_late_ply=2)
    # Late configs win over the early ones.
    assert _direct_rollout_plies("rollout", 1, -1, 2, T(ply=3), T(ply=2), T(ply=4), T(ply=1)) == dict(
        decision_ply=3, late_ply=2, truncation_ply=2, cube_ply=4, cube_late_ply=1)
    # Truncated levels keep their fixed settings.
    assert _direct_rollout_plies("truncated3", 1, -1, -1, T(ply=4), None, T(ply=4), None) == dict(
        decision_ply=1, late_ply=-1, truncation_ply=-1)
    # A 1T in-trial evaluator is refused, not silently replaced.
    with pytest.raises(ValueError, match="truncated rollout"):
        _direct_rollout_plies("rollout", 1, -1, -1, T(ply=3), None, T(rollout_trials=72), None)


def test_stage13_rollout_cube_depth_changes_the_rollout():
    """The in-trial cube depth reaches the engine: the same rollout at a different cube
    depth (same seed, same checker depth) gives a different answer."""
    import bgbot_cpp

    w13 = WeightConfig.from_model("stage13")
    board = [0, 2, 0, 2, 2, -2, 4, 0, 2, 0, 0, 0, -2, 3, 0, 0, 0, -2, 0, -4, -2, 0, 0, -2, -1, 0]

    def nd_dt(cube_ply):
        az = BgBotAnalyzer(
            weights=w13, eval_level="rollout", parallel_threads=4, n_trials=72,
            truncation_depth=0, decision_ply=1,
            checker=bgbot_cpp.TrialEvalConfig(ply=1), cube=bgbot_cpp.TrialEvalConfig(ply=cube_ply),
        )
        ca = az.cube_action(board)
        return ca.equity_nd, ca.equity_dt

    assert nd_dt(1) == nd_dt(1)
    assert nd_dt(1) != nd_dt(2)


def test_stage13_capped_search_is_independent_of_analyzer_identity():
    # Three live contexts collided in the previous two-way cache.
    results = []
    for _ in range(18):
        az = BgBotAnalyzer(eval_level="2ply", parallel_threads=1)
        cd = az.cube_action(CONTACT, max_cube_value=64)
        results.append((cd.equity_nd, cd.equity_dt, cd.should_double))
    assert len(set(results)) == 1


@pytest.mark.parametrize("level", ["2ply", "3ply", "4ply"])
@pytest.mark.parametrize("rules", [{"max_cube_value": 64}, {"away1": 3, "away2": 5}, {}])
def test_stage13_roll_details_reconstruct_search(level, rules):
    az = BgBotAnalyzer(eval_level=level, parallel_threads=4)
    cd = az.cube_action(CONTACT, incl_2ply_details=True, **rules)
    fast = az.cube_action(CONTACT, **rules)
    for key in ("nd", "dt"):
        rows = cd.details[key]
        assert len(rows) == 21
        assert all(len(r["checkers"]) == 26 and len(r["probs"]) == 5 for r in rows)
        avg = sum(r["cubeful_equity"] * (1 if r["die1"] == r["die2"] else 2)
                  for r in rows) / 36
        assert avg == pytest.approx(getattr(fast, "equity_" + key), abs=2e-6)


@pytest.mark.parametrize("level", ["1ply", "2ply", "3ply", "4ply", "truncated1", "rollout"])
@pytest.mark.parametrize("board,cube", [
    # The trailer after the Crawford game, at two scores.
    ([0, -2, 0, 0, 0, 0, 5, 0, 4, 1, 0, 0, -4, 3, 0, 0, 0, -4, 0, -4, -1, 0, 0, 0, 2, 0],
     dict(cube_value=1, cube_owner="centered", away1=3, away2=1)),
    ([0, -2, 0, 0, 0, 0, 5, 0, 4, 0, 0, 1, -4, 3, 0, 0, 0, -2, -2, -5, 0, 0, 0, 0, 2, 0],
     dict(cube_value=1, cube_owner="centered", away1=9, away2=1)),
    # Losing a 4-cube already costs the match, with neither player at match point.
    ([0, 1, 2, 3, 2, 2, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3, 1, -3, -2, -4, -3, 0],
     dict(cube_value=4, cube_owner="player", away1=5, away2=3)),
])
def test_stage13_doubles_when_a_loss_already_costs_the_match(level, board, cube):
    kwargs = {"n_trials": 36} if level == "rollout" else {}
    cd = BgBotAnalyzer(eval_level=level, parallel_threads=4, **kwargs).cube_action(board, **cube)
    assert cd.equity_nd <= cd.equity_dt < cd.equity_dp
    assert cd.should_double and cd.should_take
    assert cd.optimal_equity == cd.equity_dt


@pytest.mark.parametrize("level", ["1ply", "2ply", "3ply", "4ply", "truncated1", "rollout"])
def test_stage13_can_still_be_too_good_to_double_after_crawford(level):
    # Four checkers closed out: at 2-away an undoubled gammon wins the match,
    # and a pass gives up most of it.
    board = [4, 2, 2, 2, 3, 3, 3, 0, 0, 0, 0, 0, -5, -5, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0]
    kwargs = {"n_trials": 36} if level == "rollout" else {}
    cd = BgBotAnalyzer(eval_level=level, parallel_threads=4, **kwargs).cube_action(board, away1=2, away2=1)
    assert cd.equity_dt >= cd.equity_nd > 2.5
    assert not cd.should_double
    assert cd.optimal_equity == cd.equity_nd


@pytest.mark.parametrize("model", ["stage13", "stage14"])
@pytest.mark.parametrize("level", ["1ply", "2ply", "3ply"])
@pytest.mark.parametrize("board,chances", [
    # Win, gammon, backgammon, gammon loss, backgammon loss from S11R3 at 4-ply.
    ([0, 2, 0, 2, 2, 0, 3, 0, 2, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, -3, -9, 0], (0, 0, 0, .751, 0)),
    ([0, 3, 2, 3, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -3, 0, -3, -3, -3, 0, 0], (1, .474, 0, 0, 0)),
    ([0, 1, 3, 0, -2, 0, 0, -1, -2, 0, 0, 0, -1, 0, -1, 0, 0, 0, -1, -2, -2, -2, 0, 0, -1, 0], (1, 1, .553, 0, 0)),
    ([0, 2, 0, 2, 2, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, -1, -3, 0], (0, 0, 0, 1, .700)),
])
def test_stage13_race_chances(model, level, board, chances):
    from bgsage import WeightConfig
    p = BgBotAnalyzer(weights=WeightConfig.from_model(model), eval_level=level, parallel_threads=4).cube_action(
        board, cube_value=2, cube_owner="opponent", jacoby=False).probs
    got = (p.win, p.gammon_win, p.backgammon_win, p.gammon_loss, p.backgammon_loss)
    assert got == pytest.approx(chances, abs=.1)


def test_stage13_shows_no_backgammon_when_the_stragglers_always_escape():
    def chance(board):
        return BgBotAnalyzer(eval_level="1ply").cube_action(board, jacoby=False).probs.backgammon_win
    # The winner needs two more rolls, so the straggler has one: 2-1 is enough
    # from three steps away, but not from four.
    rest = [0] * 12 + [-2, -2, -2, -2, -2, -4, 0]
    assert chance([0, 5, 0, 0, -1, 0, 0] + rest) == 0
    assert chance([0, 5, 0, -1, 0, 0, 0] + rest) > 0


@pytest.mark.parametrize("trials", [36, 100])
def test_stage13_post_move_progress_and_stratified_error(trials):
    az = BgBotAnalyzer(eval_level="rollout", truncation_depth=1,
                       n_trials=trials, parallel_threads=4)
    progress = []
    post = az.post_move_analytics(flip_board(CONTACT), cube_owner="player", cube_value=2,
                                  progress_callback=lambda n, total, _: progress.append((n, total)))
    assert progress[-1] == (trials, trials)
    if trials == 36:
        assert post.cubeful_se == 0


def test_stage13_record_paths_replay_seed_and_basis():
    import numpy as np
    from bgsage import RolloutCancelled

    def record(threads, basis):
        az = BgBotAnalyzer(eval_level="rollout", n_trials=36, parallel_threads=threads)
        az.cancel()
        with pytest.raises(RolloutCancelled):
            az.record_paths(CONTACT)
        az.reset_cancel()
        az.set_seed(113)
        progress = []
        data = az.record_paths(CONTACT, cube_value=2, cube_owner="opponent",
                               basis_cube_value=basis, progress_callback=lambda n, t: progress.append((n, t)))
        assert progress[-1] == (36, 36)
        assert progress == sorted(progress)
        assert data["seed"] == 113
        return data

    first, second = record(1, 1), record(4, 2)
    for key in ("dice", "board_after", "cube_action", "cand_board", "winner", "luck_cl"):
        np.testing.assert_array_equal(first[key], second[key])
    for key in ("raw", "luck", "value_after"):
        np.testing.assert_allclose(first[key], 2 * second[key], equal_nan=True)
    opening = first["step_offset"]
    assert abs(first["luck"][opening].sum()) < 1e-9
    assert np.abs(first["luck_cl"][opening].sum(axis=0)).max() < 1e-9


def test_stage13_snake_2ply_uses_full_checker_set():
    # Many rolls here have dozens of candidates. PubEval discards good
    # priming plays before S13 can rank them.
    one = BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="1ply")
    two = BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="2ply")
    details = two.cube_action(SNAKE, incl_2ply_details=True).details["nd"]
    assert len(details) == 21
    for row in details:
        plays = one.checker_play(SNAKE, row["die1"], row["die2"]).moves
        picked = next(m for m in plays if m.board == row["board"])
        assert picked.equity == pytest.approx(plays[0].equity, abs=2e-6)


def test_stage13_snake_rollout_fan_matches_checker_ranking():
    one = BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="1ply")
    az = BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="rollout",
                       decision_ply=1, n_trials=36, seed=42, parallel_threads=4)
    rec = az.record_paths(SNAKE)
    for i in rec["step_offset"]:
        moves = one.checker_play(SNAKE, *map(int, rec["dice"][i])).moves
        picked = next(m for m in moves if m.board == rec["board_after"][i].tolist())
        assert picked.equity == pytest.approx(moves[0].equity, abs=2e-6)
        assert rec["cand_equity"][rec["cand_offset"][i]] == pytest.approx(picked.equity, abs=2e-6)


def test_stage13_snake_search_values_selected_boards_with_cube_heads():
    # After 22/16 18/16 every reply leaves a snake. Most are forced.
    post = SNAKE.copy()
    post[22] -= 1
    post[18] -= 1
    post[16] += 2
    trapped = flip_board(post)
    one, two, three, four = [
        BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level=f"{ply}ply", parallel_threads=4)
        for ply in range(1, 5)
    ]
    cd = two.cube_action(trapped, incl_2ply_details=True)
    expected = [0., 0., 0.]
    for row in cd.details["nd"]:
        holder = flip_board(row["board"])
        weight = (1 if row["die1"] == row["die2"] else 2) / 36
        for i, az in enumerate((one, two, three)):
            value = -az.cube_action(holder).optimal_equity
            if i == 0:
                assert row["cubeful_equity"] == pytest.approx(value, abs=2e-6)
            expected[i] += weight * value
    for i, az in enumerate((two, three, four)):
        assert az.cube_action(trapped).equity_nd == pytest.approx(expected[i], abs=2e-5)
        # One stratified half-move reaches the same selected boards.
        rollout = BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="rollout",
                                decision_ply=1, n_trials=36, truncation_depth=1,
                                truncation_ply=i + 1, parallel_threads=4)
        assert rollout.cube_action(trapped).equity_nd == pytest.approx(expected[i], abs=2e-5)
    _assert_valid_outcomes78(cd.outcomes_nd)
    batch = batch_cube_action([dict(board=trapped)] * 3, weights=WeightConfig.from_model("stage13"),
                              eval_level="2ply", n_threads=4)
    for r in batch:
        assert r.equity_nd == pytest.approx(cd.equity_nd, abs=2e-6)
        assert r.outcomes_nd.probs78 == pytest.approx(cd.outcomes_nd.probs78, abs=2e-6)


def test_stage13_classic_backgame_horizon_resolves_cube_option():
    board = flip_board([0, 0, 0, 0, 0, 1, 2, 3, 2, 0, 0, 0, -2, 3, 0, -1, 0, 0, -2, -3, -3, -4, 2, 0, 2, 0])
    one = BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="1ply")
    two = BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="2ply")
    cd = two.cube_action(board, incl_2ply_details=True)
    for row in cd.details["nd"]:
        next_cube = one.cube_action(flip_board(row["board"]))
        assert row["cubeful_equity"] == pytest.approx(-next_cube.optimal_equity, abs=2e-6)


@pytest.mark.parametrize("reply", [False, True])
def test_stage13_backgame_fan_scores_anchor_breaks_as_contact(reply):
    # In a 3-1 backgame the pinned fan used to prefer 22/16 7/3 by > .03,
    # skipping the deeper search. 7/1 7/3 keeps both anchors.
    holder = [0, 0, 1, 0, 3, 2, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -2, -3, -2, -4, 2, -4, 2, 0]
    expected = BgBotAnalyzer(eval_level="1ply").checker_play(holder, 6, 4).moves[0]
    assert expected.board[22] == expected.board[24] == 2

    # The preceding forced 5-4 reaches the same position in the reply table.
    before = [0, -2, 2, -2, 4, 2, 4, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -3, -2, -2, -3, 0, -1, 0, 0]
    start = before if reply else holder
    az = BgBotAnalyzer(
        eval_level="rollout", decision_ply=3 if reply else 1, n_trials=36, seed=3, parallel_threads=4,
    )
    rec = az.record_paths(start)
    seen = 0
    for offset, length in zip(rec["step_offset"], rec["n_steps"]):
        if reply and (length < 2 or sorted(rec["dice"][offset]) != [4, 5]):
            continue
        step = offset + int(reply)
        if sorted(rec["dice"][step]) != [4, 6]:
            continue
        if reply:
            assert flip_board(rec["board_after"][offset].tolist()) == holder
        assert rec["board_after"][step].tolist() == expected.board
        assert rec["cand_equity"][rec["cand_offset"][step]] == pytest.approx(expected.equity, abs=2e-6)
        seen += 1
    assert seen
    corrected = rec["raw"].sum() - rec["luck"][rec["luck_valid"]].sum()
    assert az.cube_action(start).equity_nd == pytest.approx(corrected / 36, abs=2e-6)


@pytest.mark.parametrize("level", ["1ply", "2ply", "3ply", "4ply", "truncated1", "rollout"])
def test_stage13_beaver_uses_the_capped_branch(level):
    board = [0, 0, 0, 0, 0, -2, 5, 0, 5, 0, 0, 0, -3, 3, 0, 0, -2, -2, 0, -4, -2, 0, 1, 0, 1, 0]
    az = BgBotAnalyzer(eval_level=level, n_trials=72, truncation_depth=3, parallel_threads=4)
    cd = az.cube_action(board, max_cube_value=4)
    assert cd.is_beaver
    assert cd.outcomes_dt.cube_probs == pytest.approx((0, 0, 1, 0, 0, 0), abs=1e-6)
    if level == "rollout":
        fixed = az.cube_action(board, cube_value=4, cube_owner="opponent", max_cube_value=4)
        assert cd.equity_dt == pytest.approx(4 * fixed.equity_nd)
        assert cd.equity_dt_se == pytest.approx(4 * fixed.equity_nd_se)


@pytest.mark.parametrize("checker,cube", [(1, 1), (2, 2), (1, 3), (3, 3)])
def test_stage13_simulator_reconstructs_no_double(checker, cube):
    from bgsage import TrialEvalConfig

    az = BgBotAnalyzer(eval_level="rollout", n_trials=36, parallel_threads=4,
                       checker=TrialEvalConfig(ply=checker), cube=TrialEvalConfig(ply=cube))
    rec = az.record_paths(CONTACT)
    vr = rec["raw"].sum() - rec["luck"][rec["luck_valid"]].sum()
    assert vr / 36 == pytest.approx(az.cube_action(CONTACT).equity_nd, abs=2e-6)
    assert set(rec["end_kind"]) == {1, 2}
    assert not rec["luck_valid"][rec["step_offset"]].any()
