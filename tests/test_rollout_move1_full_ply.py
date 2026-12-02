# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""RolloutConfig.move1_full_ply: the second half-move of each trial is played by
the trial's own checker strategy instead of the move-1 cache's 1-ply pick."""

import bgbot_cpp
from bgsage.weights import WeightConfigPair

# A harvested snake position (first row of data/s11-bg-snake-data).
BOARD = [0, 0, 0, 0, 1, 0, -1, 1, -1, 0, 0, 2, 0, 2, 3, 2, 1, 1, 2, 0, -2, 0, -2, -3, -6, 0]


def _rollout(ply, **options):
    w = WeightConfigPair.from_model("stage11")
    paths, hidden = w.weight_args
    strat = bgbot_cpp.create_rollout(
        w.strategy_type, paths, hidden, n_trials=144, truncation_depth=0,
        decision_ply=ply, n_threads=0, enable_vr=True,
        checker=bgbot_cpp.TrialEvalConfig(ply=ply), late_threshold=9999,
        ultra_late_threshold=9999, **options)
    strat.set_move_filter(bgbot_cpp.PubEval())
    return list(strat.rollout_position(BOARD).mean_probs)


def test_default_is_unchanged():
    assert _rollout(2, move1_full_ply=False) == _rollout(2)


def test_full_ply_move_one_changes_the_rollout():
    assert _rollout(2, move1_full_ply=True) != _rollout(2)


def test_one_ply_trials_are_unaffected():
    # With 1-ply trial play the cache's 1-ply pick is already the trial's own.
    assert _rollout(1, move1_full_ply=True) == _rollout(1)
