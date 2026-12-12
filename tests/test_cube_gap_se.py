# SPDX-License-Identifier: MPL-2.0
"""Paired uncertainty of the reported Double/Take (or Beaver) minus No Double."""

import math

import pytest

from .record_paths_regression_cases import STARTING_BOARD, BgBotAnalyzer
from bgsage import WeightConfig

BEAVER = [0, 0, 0, 0, 0, -2, 5, 0, 5, 0, 0, 0, -3, 3, 0, 0, -2, -2, 0, -4, -2, 0, 1, 0, 1, 0]


def rollout(model, trials=72, depth=3, **kwargs):
    return BgBotAnalyzer(
        weights=WeightConfig.from_model(model), eval_level="rollout",
        n_trials=trials, truncation_depth=depth, parallel_threads=4, **kwargs,
    )


@pytest.mark.parametrize("model", ["stage12", "stage13"])
@pytest.mark.parametrize("rules", [dict(beaver=False), dict(away1=5, away2=3)])
def test_positive_covariance_reduces_gap_error(model, rules):
    result = rollout(model).cube_action(STARTING_BOARD, **rules)
    independent = math.hypot(result.equity_nd_se, result.equity_dt_se)
    assert 0 < result.equity_double_gap_se < 0.8 * independent


@pytest.mark.parametrize("model", ["stage12", "stage13"])
@pytest.mark.parametrize("rules", [
    dict(beaver=False), dict(away1=5, away2=3), dict(beaver=True),
    dict(beaver=True, max_cube_value=4),
])
def test_two_trial_gap(model, rules):
    # Two observations have correlation +1 or -1. The paired SE must equal
    # the absolute difference or the sum of the branch SEs in the same units.
    board = BEAVER if "max_cube_value" in rules else STARTING_BOARD
    r = rollout(model, trials=2, seed=42).cube_action(board, **rules)
    assert r.is_beaver == rules.get("beaver", False)
    nd, dt = r.equity_nd_se, r.equity_dt_se
    if model == "stage12" and r.is_beaver and "max_cube_value" not in rules:
        dt *= 2  # The legacy branch SE still describes the ordinary take.
    assert min(nd, dt) > 0
    assert min(abs(r.equity_double_gap_se - x) for x in (abs(dt - nd), dt + nd)) < 2e-6


@pytest.mark.parametrize("rules", [dict(beaver=False), dict(beaver=True, max_cube_value=4)])
def test_stage12_target_se_pools_paired_trials(rules):
    # Reconstruct the pooled variance from both batch errors and means.
    n = 36
    board = BEAVER if rules["beaver"] else STARTING_BOARD
    a = rollout("stage12", n, seed=42)
    first = a.cube_action(board, **rules)
    a.set_seed(42 + 0x9E3779B9)
    second = a.cube_action(board, **rules)
    pooled = rollout("stage12", n, seed=42, target_se=1e-10, max_batches=2).cube_action(board, **rules)
    assert first.is_beaver == second.is_beaver == pooled.is_beaver == rules["beaver"]
    delta = (first.equity_dt - first.equity_nd) - (second.equity_dt - second.equity_nd)
    variance = (first.equity_double_gap_se**2 + second.equity_double_gap_se**2) / 4
    variance += delta**2 / (8 * n)
    assert pooled.equity_double_gap_se == pytest.approx(math.sqrt(variance), abs=1e-7)


@pytest.mark.parametrize("model", ["stage12", "stage13"])
def test_no_sampling_or_no_difference(model):
    static = BgBotAnalyzer(weights=WeightConfig.from_model(model), eval_level="1ply")
    assert static.cube_action(STARTING_BOARD).equity_double_gap_se is None
    dead = rollout(model).cube_action(STARTING_BOARD, cube_value=2, cube_owner="player", max_cube_value=2)
    assert dead.equity_nd == dead.equity_dt
    assert dead.equity_double_gap_se == pytest.approx(0, abs=1e-8)


def test_stage13_exact_first_roll_has_no_sampling_error():
    result = rollout("stage13", trials=36, depth=1).cube_action(BEAVER, max_cube_value=4)
    assert result.is_beaver
    assert result.equity_double_gap_se == 0
