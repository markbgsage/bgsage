# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Stage 13 cube rollouts pair the dice while each branch plays its own board."""

import numpy as np
import pytest

from .record_paths_regression_cases import BgBotAnalyzer, bgbot_cpp
from bgsage import DirectCubefulAnalyzer, WeightConfig, flip_board


BACKGAME = [0, 2, -2, -3, 2, 3, 3, 3, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -2, -2, -2, -1, -1, -2, 0]
CONTACT = [0, -1, 0, 0, 3, -2, 3, 3, 2, 0, 2, 0, 0, 0, 0, 0, 2, -1, -1, -2, -2, -3, -2, 0, -1, 0]
BEAVER = [0, 0, 0, 0, 0, -2, 5, 0, 5, 0, 0, 0, -3, 3, 0, 0, -2, -2, 0, -4, -2, 0, 1, 0, 1, 0]


def test_3t_backgame_take_at_default_trial_count():
    # The 7-play + 3P cutoff passed here at +1.012. Four independent full
    # batches gave +0.960 under 3T's in-trial policy, +0.938 keeping 3P.
    a = BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="truncated3",
                      parallel_threads=4, seed=42)
    result = a.cube_action(BACKGAME)
    assert result.should_double and result.should_take and not result.is_beaver
    assert result.equity_dt == pytest.approx(0.960, abs=0.035)


def test_3t_cube_horizon_is_selected_per_position_and_preserves_overrides():
    engine = DirectCubefulAnalyzer(model="stage13").engine
    deep = BACKGAME.copy()
    deep[1], deep[2] = deep[2], deep[1]  # 1-3 backgame
    middle = BACKGAME.copy()
    middle[3], middle[4] = middle[4], middle[3]  # 2-4 backgame
    cases = [
        (dict(board=BACKGAME), 17, 2),
        (dict(board=flip_board(deep), cube_value=2, cube_owner="player"), 18, 2),
        (dict(board=middle), 7, 3),
        (dict(board=CONTACT), 7, 3),
        (dict(board=BACKGAME, away1=5, away2=3), 7, 3),
        (dict(board=BACKGAME, gammonless=1), 7, 3),
        (dict(board=BACKGAME, max_cube_value=1), 7, 3),
    ]

    def run(items, level=3, **kw):
        return engine.batch_rollout_cube(items, level_code=level, n_trials_override=36,
                                         n_threads=4, seed=1729, **kw)

    def values(r):
        return (r.equity_nd, r.equity_dt, r.equity_nd_se, r.equity_dt_se,
                r.equity_double_gap_se, r.cubeless_equity)

    # Rebuild the preset using only explicit custom settings. The 2P finish
    # averages over the trailer's roll regardless of who rolled first.
    presets = run([row for row, _, _ in cases])
    for actual, (row, depth, leaf) in zip(presets, cases, strict=True):
        expected, = run([row], level=0, truncation_depth=depth, truncation_ply=leaf,
                        decision_ply=3, late_ply=2, late_threshold=2)
        assert values(actual) == pytest.approx(values(expected), abs=2e-6)

    # A partial override keeps the usual defaults for the unspecified fields.
    root = [dict(board=BACKGAME)]
    old, = run(root, truncation_depth=7, truncation_ply=3)
    for override in (dict(truncation_depth=7), dict(truncation_ply=3)):
        explicit, = run(root, **override)
        assert values(explicit) == pytest.approx(values(old), abs=2e-6)


def test_3t_checker_candidates_keep_the_same_horizon_when_an_anchor_breaks():
    analyzer = DirectCubefulAnalyzer(model="stage13", eval_level="truncated3", parallel_threads=4)
    engine = analyzer.engine
    board = [0, 0, -2, -2, 3, 1, 5, 0, 2, 0, 0, -2, -3, 3, 1, -1, 0, -1, 0, -2, -2, 0, 0, 0, 0, 0]
    row = dict(board=flip_board(board), die1=6, die2=5, cube_value=2, cube_owner="player")

    def rolled(**kw):
        moves, = engine.batch_rollout_checker([row], level_code=3, n_threads=4,
                                               n_trials_override=36, **kw)
        return {tuple(m.board): m.equity for m in moves if m.eval_ply == 0}

    actual = rolled()
    assert {"deep", "none"} <= {bgbot_cpp.backgame_category(list(b)) for b in actual}
    assert actual == pytest.approx(rolled(truncation_depth=7, truncation_ply=3), abs=2e-6)
    for post, equity in actual.items():
        single = analyzer.post_move_analytics(list(post), cube_owner="player", cube_value=2,
                                               n_trials_override=36)
        assert single.cubeful_equity == pytest.approx(equity, abs=2e-6)


def test_stage14_keeps_its_3t_horizon():
    engine = DirectCubefulAnalyzer(model="stage14").engine
    kw = dict(positions=[dict(board=BACKGAME)], level_code=3, n_trials_override=36, n_threads=4)
    preset, = engine.batch_rollout_cube(**kw)
    fixed, = engine.batch_rollout_cube(**kw, truncation_depth=7, truncation_ply=3)
    assert (preset.equity_nd, preset.equity_dt) == pytest.approx(
        (fixed.equity_nd, fixed.equity_dt), abs=2e-6)


@pytest.mark.parametrize("depth", [1, 2])
def test_opening_and_reply_at_the_taken_cube(depth):
    # A complete opening stratum (or all opening/reply pairs) has zero
    # average roll luck. Reconstruct DT without using the rollout driver.
    weights = WeightConfig.from_model("stage13")
    one = BgBotAnalyzer(weights=weights, eval_level="1ply")
    rolls = [(hi, lo, 1 if lo == hi else 2) for hi in range(1, 7) for lo in range(1, hi + 1)]
    expected = 0.0
    for d1, d2, w in rolls:
        opening = one.checker_play(BACKGAME, d1, d2, 2, "opponent").moves[0]
        reply = flip_board(opening.board)
        cube = one.cube_action(reply, 2, "player")
        assert not cube.should_double
        if depth == 1:
            expected -= w * cube.equity_nd
            continue
        for d3, d4, v in rolls:
            play = one.checker_play(reply, d3, d4, 2, "player").moves[0]
            expected += w * v * one.cube_action(flip_board(play.board), 2, "opponent").equity_nd

    trials = 36 ** depth
    az = BgBotAnalyzer(weights=weights, eval_level="rollout", n_trials=trials,
                       decision_ply=1, truncation_depth=depth, parallel_threads=4)
    assert az.cube_action(BACKGAME).equity_dt == pytest.approx(2 * expected / trials, abs=1e-5)


@pytest.mark.parametrize("level, board, cube, owner, rules, accepted", [
    ("truncated3", BACKGAME, 1, "centered", {}, 2),
    ("truncated2", CONTACT, 2, "player", {"beaver": False}, 4),
    ("truncated1", CONTACT, 1, "centered", {"away1": 5, "away2": 3}, 2),
    ("truncated1", BEAVER, 1, "centered", {"max_cube_value": 8}, 4),
])
def test_accepted_branch_matches_standalone(level, board, cube, owner, rules, accepted):
    az = BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level=level,
                       parallel_threads=4, seed=42)
    both = az.cube_action(board, cube, owner, **rules)
    assert both.is_beaver == (accepted == 4 * cube)
    # Same roller, same seed, only the post-acceptance cube is in play.
    fixed = az.cube_action(board, accepted, "opponent", **rules)

    def original_units(equity):
        if "away1" in rules:
            score = rules["away1"], rules["away2"]
            mwc = bgbot_cpp.eq2mwc(equity, *score, accepted)
            return bgbot_cpp.mwc2eq(mwc, *score, cube)
        return equity * accepted / cube

    dt = original_units(fixed.equity_nd)
    se = original_units(fixed.equity_nd + fixed.equity_nd_se) - dt
    assert both.equity_dt == pytest.approx(dt, abs=1e-5)
    assert both.equity_dt_se == pytest.approx(se, abs=1e-5)
    # The raw 78 classes are relative to the starting cube. Compare their
    # absolute settlement levels and the winner instead.
    assert both.outcomes_dt.cube_probs == pytest.approx(fixed.outcomes_nd.cube_probs, abs=1e-5)
    assert both.outcomes_dt.win == pytest.approx(fixed.outcomes_nd.win, abs=1e-5)


@pytest.mark.parametrize("model, ply, board", [
    ("stage13", 1, BACKGAME),
    ("stage13", 2, CONTACT),
    ("stage14", 2, CONTACT),
])
def test_full_rollout_pairs_separately_recorded_checker_paths(model, ply, board):
    az = BgBotAnalyzer(weights=WeightConfig.from_model(model), eval_level="rollout",
                       n_trials=72, seed=42, parallel_threads=4, decision_ply=ply)
    both = az.cube_action(board)
    assert not both.is_beaver
    nd = az.record_paths(board)
    dt = az.record_paths(board, 2, "opponent", basis_cube_value=1)

    # No dice are thrown on a pass. Compare every actual roll up to
    # settlement of the shorter path, even after the checker boards differ.
    def rolled(paths, trial):
        start = paths["step_offset"][trial]
        end = start + paths["n_steps"][trial]
        if paths["cube_action"][end - 1] == 4:
            end -= 1
        return paths["dice"][start:end]

    for trial in range(nd["n_trials"]):
        left, right = rolled(nd, trial), rolled(dt, trial)
        n = min(len(left), len(right))
        np.testing.assert_array_equal(left[:n], right[:n])

    # After 43, every 21 reply ties at -1 with a centered cube. The player
    # who took on 2 must keep the 23-point anchor, even on identical dice.
    opening = nd["dice"][nd["step_offset"]]
    if board == BACKGAME:
        trial, = np.flatnonzero((opening == [4, 3]).all(axis=1) &
                                (nd["dice"][nd["step_offset"] + 1] == [2, 1]).all(axis=1))
        i, j = nd["step_offset"][trial], dt["step_offset"][trial]
        np.testing.assert_array_equal(nd["board_after"][i], dt["board_after"][j])
        assert nd["board_after"][i + 1, 23] == 1
        assert dt["board_after"][j + 1, 23] == 2

    def adjusted(paths):
        luck = np.where(paths["luck_valid"], paths["luck"], 0.0)
        return paths["raw"] - np.add.reduceat(luck, paths["step_offset"])

    x, y = adjusted(nd), adjusted(dt)
    assert both.equity_nd == pytest.approx(x.mean(), abs=2e-6)
    assert both.equity_dt == pytest.approx(y.mean(), abs=2e-6)

    # Reconstruct the actual paired SE, including the covariance of paths
    # whose moves or lengths differ. Each first-roll stratum has 2 or 4 trials.
    differences = y - x
    variance = 0.0
    for roll in np.unique(opening, axis=0):
        sample = differences[(opening == roll).all(axis=1)]
        variance += len(sample) * sample.var(ddof=1)
    assert both.equity_double_gap_se == pytest.approx(np.sqrt(variance) / len(x), abs=2e-6)
