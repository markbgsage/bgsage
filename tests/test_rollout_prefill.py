# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Parallel cubeful rollouts must read complete opening-move cache entries."""

import json
from pathlib import Path

import pytest
import bgbot_cpp as native

from bgsage import BgBotAnalyzer, TrialEvalConfig, WeightConfig, flip_board


BENCHMARK = Path(__file__).resolve().parents[1] / "data" / "multi_ply_benchmark"


@pytest.mark.parametrize(
    "level,api,position_id,seed,repetitions",
    [
        ("truncated1", "cube_action", "cube-money-anchoring-07", 3972021868, 8),
        ("truncated2", "checker_play", "checker-money-priming-10", 2570830711, 3),
    ],
)
def test_parallel_prefill_matches_serial(level, api, position_id, seed, repetitions):
    # These seeded public calls previously returned different means and standard
    # errors when an early trial wrote a move-1 table alongside its prefill worker.
    positions = json.loads((BENCHMARK / f"{api}.json").read_text(encoding="utf-8"))
    inputs = next(row["inputs"] for row in positions["positions"] if row["id"] == position_id)
    weights = WeightConfig.from_model("stage11")
    serial = BgBotAnalyzer(weights=weights, eval_level=level, parallel_threads=1)
    serial.set_seed(seed)
    expected = getattr(serial, api)(**inputs)

    parallel = BgBotAnalyzer(weights=weights, eval_level=level, parallel_threads=16)
    for _ in range(repetitions):
        parallel.set_seed(seed)
        assert getattr(parallel, api)(**inputs) == expected


def test_partial_opening_stratum_preserves_shared_reply():
    # Trial 37 reuses one opening in the second dice stratum. Move-0 VR is
    # active at this budget, and move 1 reads the reply to the cached opening.
    positions = json.loads((BENCHMARK / "cube_action.json").read_text(encoding="utf-8"))
    inputs = next(row["inputs"] for row in positions["positions"]
                  if row["id"] == "cube-money-attacking-01")
    options = dict(weights=WeightConfig.from_model("stage11"), eval_level="rollout",
                   n_trials=37, truncation_depth=3, decision_ply=1, truncation_ply=2,
                   seed=1720888050, cubeful=True,
                   cube_vig="janowski")  # the checkpoints below are Janowski values
    serial = BgBotAnalyzer(parallel_threads=1, **options).cube_action(**inputs)
    # Fixed-seed checkpoint values also catch a repeatable error shared by
    # both schedulers. Leave room for rounding between CPU math kernels.
    assert (serial.probs.win, serial.equity_nd, serial.equity_dt) == pytest.approx(
        (0.58453101, 0.43491504, 0.35707748), abs=1e-5
    )
    assert BgBotAnalyzer(parallel_threads=4, **options).cube_action(**inputs) == serial


@pytest.mark.parametrize("purpose", ["checker", "checker_late", "cube"])
def test_nested_trial_keeps_its_parents_legal_boards(purpose):
    # An inner checker rollout can revisit both the opening prefill and trial
    # generators on its parent's worker while a selected index is still live.
    positions = json.loads((BENCHMARK / "cube_action.json").read_text(encoding="utf-8"))
    inputs = next(row["inputs"] for row in positions["positions"]
                  if row["id"] == "cube-money-attacking-01")
    options = dict(weights=WeightConfig.from_model("stage11"), eval_level="rollout",
                   n_trials=4, truncation_depth=3, decision_ply=1, truncation_ply=1,
                   late_threshold=2, seed=1720888050, cubeful=True,
                   cube_vig="janowski")  # the checkpoints below are Janowski values
    options[purpose] = TrialEvalConfig(rollout_trials=2, rollout_depth=1, rollout_ply=1)
    serial = BgBotAnalyzer(parallel_threads=1, **options).cube_action(**inputs)
    assert serial.optimal_action == "No Double"
    if purpose in ("checker", "checker_late"):
        # Late-only nestings once agreed across workers while both indexed a
        # child board. Check the chosen branch and the other branch value.
        assert (serial.equity_nd, serial.equity_dt) == pytest.approx(
            (0.40211417, 0.33677240), abs=1e-5
        )
    assert BgBotAnalyzer(parallel_threads=2, **options).cube_action(**inputs) == serial


def test_final_vr_probabilities_and_equity_in_both_perspectives():
    # A legal opening 3-1 endpoint. These 4-trial samples yield negative raw
    # backgammon estimates with both fixed and target-SE accumulation.
    board = [0, -2, 0, 0, 0, 1, 4, 0, 3, 0, 1, 0, -5, 4, 0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2, 0]
    pre_roll = flip_board(board)
    w = WeightConfig.from_model("stage11")
    args = (w.strategy_type, w.weight_paths_list, w.hidden_sizes_list)
    owner = native.CubeOwner.CENTERED
    fixed = native.create_rollout(*args, n_trials=4, n_threads=1, seed=4)
    post = fixed.cubeful_evaluate_board(board, board, cube_value=1, owner=owner)
    pre = fixed.cube_decision(pre_roll, 1, owner)
    cubeless = fixed.evaluate_board(board, board)
    adaptive = native.create_rollout(*args, n_trials=4, n_threads=1, seed=123,
                                     target_se=1e-10, max_batches=2)
    pooled = adaptive.cube_decision(pre_roll, 1, owner)

    assert pre["probs"][2] == post["probs"][4] == cubeless["probs"][4] == pooled["probs"][4] == 0.
    assert post["cubeful_equity"] == -pre["optimal_equity"]
    assert post["equity"] == -pre["cubeless_equity"]
    for d, key in ((post, "equity"), (cubeless, "equity"),
                   (pre, "cubeless_equity"), (pooled, "cubeless_equity")):
        win, gw, bw, gl, bl = d["probs"]
        assert 0 <= bw <= gw <= win <= 1
        assert 0 <= bl <= gl <= 1 - win
        assert d[key] == pytest.approx(2*win - 1 + gw - gl + bw - bl, abs=1e-7)
    for d in (post, cubeless):
        # The negative tail was projected only after estimating its standard
        # error. The independent scalar VR diagnostic retains its raw value.
        assert d["prob_std_errors"][4] > 0
        assert d["scalar_vr_equity"] - d["equity"] > .001


def test_bearoff_rollout_moves_use_one_source_for_probs_and_cubeless_equity():
    from bgsage.weights import bearoff_db_path

    board = [0, 1, 0, 0, 3, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -4, -1, 0, 0, -2, -1, 0]
    db = native.BearoffDB()
    assert db.load(bearoff_db_path())
    engine = BgBotAnalyzer(weights=WeightConfig.from_model("stage11"), eval_level="rollout",
                           n_trials=4, parallel_threads=1, seed=4, bearoff_db=True)
    moves = engine.checker_play(board, 3, 2).moves
    rolled = [m for m in moves if m.eval_level == "Rollout"]
    assert rolled
    for move in rolled:
        exact = db.lookup_probs(move.board, post_move=True)
        assert move.probs.to_list() == exact
        assert move.cubeless_equity == pytest.approx(move.probs.equity, abs=1e-7)
        post = engine.post_move_analytics(move.board)
        assert post.probs == move.probs
        assert post.cubeless_equity == move.cubeless_equity
