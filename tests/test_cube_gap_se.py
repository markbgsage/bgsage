# SPDX-License-Identifier: MPL-2.0
"""The standard error of a cube rollout's doubling gap.

A cube rollout scores No Double and Double/Take on the same trial games, so the
two branch means are strongly correlated. The question a player asks -- double
or not? -- is about their difference, whose standard error is

    sqrt(nd_se^2 + dt_se^2 - 2 cov(nd, dt))

and is much smaller than the sqrt(nd_se^2 + dt_se^2) a caller would get by
treating the branches as independent. `equity_double_gap_se` reports it.
"""

import math
import statistics

import pytest

import bgbot_cpp
from bgsage.weights import WeightConfig

# Opening 3-1 played 8/5 6/5: an ordinary contact position.
CONTACT = [0, -2, 0, 0, 0, 2, 4, 0, 2, 0, 0, 0, -5, 5,
           0, 0, 0, -3, 0, -5, 0, 0, 0, 0, 2, 0]
CENTERED = bgbot_cpp.CubeOwner.CENTERED


def _rollout(n_trials=1296, seed=42):
    w = WeightConfig.default()
    return bgbot_cpp.create_rollout(
        w.strategy_type, w.weight_paths_list, w.hidden_sizes_list,
        n_trials=n_trials, truncation_depth=0, decision_ply=1,
        n_threads=0, seed=seed)


@pytest.mark.parametrize("away1,away2", [(0, 0), (5, 5)])
def test_gap_se_is_the_paired_one(away1, away2):
    """Reported for money and match play, and well below the independent
    figure: the branches share their trials."""
    r = _rollout().cube_decision(CONTACT, 1, CENTERED, away1, away2, False, beaver=False)
    gap = r["equity_double_gap_se"]
    independent = math.hypot(r["equity_nd_se"], r["equity_dt_se"])
    assert gap > 0
    assert gap < 0.8 * independent, (
        f"gap SE {gap:.4f} is not much below the independent {independent:.4f}: "
        "the covariance is not being subtracted")


def test_gap_se_matches_seed_to_seed_spread():
    """The reported SE predicts how much the gap actually moves between
    independent rollouts. Twelve seeds estimate a spread to about +-20%, so the
    bounds are loose; a wrong sign on the covariance or a missing factor of
    sqrt(n) falls far outside them."""
    gaps, reported = [], []
    for seed in range(1, 13):
        r = _rollout(seed=seed).cube_decision(CONTACT, 1, CENTERED, 0, 0, False, beaver=False)
        gaps.append(r["equity_dt"] - r["equity_nd"])
        reported.append(r["equity_double_gap_se"])
    ratio = statistics.stdev(gaps) / statistics.mean(reported)
    assert 0.5 < ratio < 1.6, f"seed spread / reported gap SE = {ratio:.2f}"
