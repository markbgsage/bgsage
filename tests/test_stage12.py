# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Production tests for Stage 12 (HybridNNUE-Funnel + h0 distilled cube-vig)."""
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

import bgbot_cpp as native
from bgsage import (
    STARTING_BOARD,
    BgBotAnalyzer,
    WeightConfig,
    batch_checker_play,
    batch_cube_action,
    batch_evaluate,
    batch_post_move_evaluate,
    flip_board,
)

CONTACT = [0, -1, 0, 0, 3, -2, 3, 3, 2, 0, 2, 0, 0, 0, 0, 0, 2, -1, -1, -2, -2, -3, -2, 0, -1, 0]
RACE = [0, 6, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, -2, 0, -2, 0, 0, 0, -1, -5, -5, 0, 0, 0, 0, 0]
SNAKE = [0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 2, 3, 3, 2, 2, 1, -7, -7, 0]
BEAROFF = [0, 1, 0, 2, 3, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -6, -3, -2, -2, 0, 0, 0]


def test_stage12_is_compact():
    w = WeightConfig.from_model("stage12")
    w.validate()
    assert w.strategy_type == "hybrid_funnel"
    assert len(w.weight_paths_list) == 2
    assert len(w.hidden_sizes_list) == 2
    total_bytes = sum(Path(p).stat().st_size for p in w.weight_paths_list)
    assert 1_500_000 < total_bytes < 5_500_000
    assert Path(w.weight_paths_list[1]).read_bytes()[:4] == b"2FNH"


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
    ],
)
@pytest.mark.parametrize("board", [STARTING_BOARD, CONTACT, RACE, BEAROFF])
def test_stage12_1ply_scalar_batch_and_post_move_parity(board, rules):
    az = BgBotAnalyzer(weights=WeightConfig.from_model("stage12"), eval_level="1ply")
    batch_kw = {k: rules[k] for k in ("jacoby", "beaver") if k in rules}
    batch_kw["weights"] = WeightConfig.from_model("stage12")
    pos_rules = {k: v for k, v in rules.items() if k not in ("jacoby", "beaver")}

    ca = az.cube_action(board, **rules)
    bca = batch_cube_action([dict(board=list(board), **pos_rules)], **batch_kw)[0]
    assert ca.optimal_action == bca.optimal_action
    assert ca.equity_nd == pytest.approx(bca.equity_nd, abs=2e-6)
    assert ca.equity_dt == pytest.approx(bca.equity_dt, abs=2e-6)
    assert ca.optimal_equity == pytest.approx(bca.optimal_equity, abs=2e-6)

    ev = batch_evaluate([dict(board=list(board), **pos_rules)], **batch_kw)[0]
    assert ev.cubeful_equity == pytest.approx(ca.equity_nd, abs=2e-6)

    flipped_owner = {"centered": "centered", "player": "opponent", "opponent": "player"}[
        rules.get("cube_owner", "centered")
    ]
    post_rules = dict(rules)
    post_rules["cube_owner"] = flipped_owner
    if "away1" in post_rules:
        post_rules["away1"], post_rules["away2"] = rules["away2"], rules["away1"]
    post_pos_rules = {k: v for k, v in post_rules.items() if k not in ("jacoby", "beaver")}
    pm = az.post_move_analytics(flip_board(list(board)), **post_rules)
    bpm = batch_post_move_evaluate([dict(board=flip_board(list(board)), **post_pos_rules)], **batch_kw)[0]
    assert pm.cubeful_equity == pytest.approx(-ca.optimal_equity, abs=2e-6)
    assert bpm.cubeful_equity == pytest.approx(pm.cubeful_equity, abs=2e-6)

    chk = az.checker_play(board, 3, 1, **rules)
    bchk = batch_checker_play([dict(board=list(board), die1=3, die2=1, **pos_rules)], **batch_kw)[0]
    assert len(chk.moves) == len(bchk.moves)
    if chk.moves:
        assert chk.moves[0].board == bchk.moves[0].board
        for m_s, m_b in zip(chk.moves, bchk.moves):
            assert m_s.equity == pytest.approx(m_b.equity, abs=1e-5)
            assert m_s.cubeless_equity == pytest.approx(m_b.cubeless_equity, abs=1e-5)


@pytest.mark.parametrize(
    "rules",
    [
        dict(),
        dict(away1=3, away2=5, cube_value=2, cube_owner="player"),
        dict(cube_value=2, cube_owner="centered", max_cube_value=4),
    ],
)
def test_stage12_2ply_money_match_and_capped(rules):
    az2 = BgBotAnalyzer(weights=WeightConfig.from_model("stage12"), eval_level="2ply", parallel_threads=2)
    ca = az2.cube_action(CONTACT, **rules)
    assert -3.0 <= ca.optimal_equity <= 3.0
    chk = az2.checker_play(CONTACT, 4, 2, **rules)
    assert len(chk.moves) > 0
    assert chk.moves[0].eval_level == "2-ply"


def test_stage12_snake_root_pinning_and_toggle():
    w = WeightConfig.from_model("stage12")
    hf = native.HybridFunnelStrategy(w.weight_paths_list, w.hidden_sizes_list, "branch_net")
    assert hf.root_pinned() == [18]
    assert hf.root_pin_for(SNAKE) == 18
    assert hf.root_pin_for(flip_board(SNAKE)) == 18
    assert hf.root_pin_for(list(STARTING_BOARD)) == -1
    assert hf.root_pin_for(RACE) == -1

    hf.set_root_pinned([])
    assert hf.root_pin_for(SNAKE) == -1


def test_stage12_truncated_rollout_and_legacy_models_intact():
    ro = BgBotAnalyzer(weights=WeightConfig.from_model("stage12"), eval_level="truncated1", n_trials=36, parallel_threads=2)
    res = ro.cube_action(CONTACT)
    assert -3.0 <= res.optimal_equity <= 3.0

    s11r3 = BgBotAnalyzer(weights=WeightConfig.from_model("stage11r3"), eval_level="1ply")
    ca_legacy = s11r3.cube_action(CONTACT)
    assert -3.0 <= ca_legacy.optimal_equity <= 3.0


def test_stage12_double_pass_cash_settles_checker_and_1t_cube_rollout():
    # When every reply faces an opponent Double/Pass cash on a centered Jacoby cube,
    # Stage 12 settles cashing candidates at -1.0 and ranks by cubeless gammon-saving
    # merit rather than routing-head drift, keeping 1T shared-trajectory DT rollouts accurate.
    underdog = [0, 0, 1, -2, 0, 2, 4, 2, 2, 2, 0, 0, 0, -1, 0, 0, 0, -2, -3, -3, -2, -2, 0, 1, 1, 0]
    az1 = BgBotAnalyzer(weights=WeightConfig.from_model("stage12"), eval_level="1ply", cubeful=True)
    scalar = az1.checker_play(underdog, 5, 3, cube_value=1, cube_owner="centered", jacoby=True, beaver=True)
    batch = batch_checker_play([dict(board=underdog, die1=5, die2=3, cube_value=1, cube_owner="centered")], weights=WeightConfig.from_model("stage12"))[0]
    assert scalar.moves[0].board == batch.moves[0].board
    assert scalar.moves[0].equity == pytest.approx(-1.0, abs=1e-6)
    assert batch.moves[0].equity == pytest.approx(-1.0, abs=1e-6)
    # Must pick the prime-making move (~29.7% gammon loss), not the 4-blot play (~46.7% gammon loss).
    assert scalar.moves[0].probs.gammon_loss < 0.32

    priming_double = [0, -1, -1, 0, 2, 2, 3, 2, 2, 1, 0, 0, 0, 1, 0, 0, -2, -2, -2, -4, -2, 0, 2, -1, 0, 0]
    az_1t = BgBotAnalyzer(weights=WeightConfig.from_model("stage12"), eval_level="truncated1", cubeful=True, parallel_threads=2)
    ca_1t = az_1t.cube_action(priming_double, cube_value=1, cube_owner="centered", jacoby=True, beaver=True)
    assert ca_1t.should_double and ca_1t.should_take
    assert ca_1t.equity_dt < 0.90


def test_stage12_dual_stem_backgame_specialist_0ulp_determinism():
    massive = [0, -2, -2, -2, -3, -2, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 3, 3, 2, 2, 0, -3, -3, 0, 0]
    deep_31 = [0, -2, -2, -3, -2, -2, -2, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2, 2, 2, 0, 0, 0, 2, 0, 3, 0]
    a1 = BgBotAnalyzer(weights=WeightConfig.from_model("stage12"), eval_level="2ply", parallel_threads=1)
    a4 = BgBotAnalyzer(weights=WeightConfig.from_model("stage12"), eval_level="2ply", parallel_threads=4)
    for bd in (SNAKE, massive, deep_31):
        r1 = a1.checker_play(bd, 6, 2)
        r4 = a4.checker_play(bd, 6, 2)
        assert [m.equity for m in r1.moves] == [m.equity for m in r4.moves]
        c_plain = a1.cube_action(bd, incl_2ply_details=False)
        c_det = a4.cube_action(bd, incl_2ply_details=True)
        assert c_plain.equity_nd == c_det.equity_nd
        assert c_plain.equity_dt == c_det.equity_dt

