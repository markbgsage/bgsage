# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Golden branches from the frozen S11R2 population fit, in current-cube units."""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "build")]
if os.name == "nt" and os.environ.get("CUDA_PATH"):
    _dll_paths = [os.add_dll_directory(str(p)) for p in
                  (Path(os.environ["CUDA_PATH"])/"bin", Path(os.environ["CUDA_PATH"])/"bin"/"x64")
                  if p.is_dir()]

from bgsage import (BgBotAnalyzer, WeightConfig, batch_cube_action, batch_checker_play,
                    batch_post_move_evaluate, flip_board)

CONTACT = [0,-1,0,0,3,-2,3,3,2,0,2,0,0,0,0,0,2,-1,-1,-2,-2,-3,-2,0,-1,0]
RACE = [0,6,0,1,0,0,0,0,0,0,0,0,-2,0,-2,0,0,0,-1,-5,-5,0,0,0,0,0]
CERTAIN_GAMMON = [0,1,0,0,0,0,0,0,0,0,0,-1,-5,0,-1,0,0,-2,0,-2,0,0,-1,0,-3,0]
GAMMON_PARENT = [0,3,0,1,0,0,2,0,2,0,0,0,0,4,2,1,0,0,0,0,0,0,0,0,-1,0]
PARENT_CHANGED_ROUTE = [0,-2,2,2,2,-3,3,4,0,0,0,0,-2,0,0,0,1,-2,0,-3,-2,-1,0,0,0,1]
NEXT_ROLLER = [0,0,0,0,1,2,3,0,2,-2,0,0,0,2,0,0,0,0,-4,-3,3,-2,-2,-2,2,0]


@pytest.fixture(scope="module")
def engines():
    weights = WeightConfig.from_model("stage11r")
    return (BgBotAnalyzer(weights=weights, eval_level="1ply", cubeful=True),
            BgBotAnalyzer(weights=weights, eval_level="1ply", cubeful=True, cube_vig="ridge"))


def test_selects_frozen_branches_and_changes_an_offer(engines):
    original, ridge = engines
    default = original.cube_action(CONTACT)
    candidate = ridge.cube_action(CONTACT)
    assert default.optimal_action == "Double/Take"
    assert (default.equity_nd, default.equity_dt) == pytest.approx((.55487323, .56241727), abs=2e-5)
    assert candidate.optimal_action == "No Double"
    assert (candidate.equity_nd, candidate.equity_dt) == pytest.approx((.59484136, .57187000), abs=2e-5)
    assert candidate.probs == default.probs
    assert original.cube_action(CONTACT) == default
    batch = batch_cube_action([dict(board=CONTACT)], weights=WeightConfig.from_model("stage11r"), cube_vig="ridge")[0]
    assert batch.optimal_equity == pytest.approx(candidate.optimal_equity, abs=2e-6)


def test_race_and_opponent_on_roll(engines):
    _, ridge = engines
    current = ridge.cube_action(RACE, 2, "opponent")
    assert (current.cubeless_equity, current.optimal_equity) == pytest.approx((1.9368718, 1.9286972), abs=2e-5)
    assert not current.should_double
    previous = ridge.post_move_analytics(flip_board(RACE), "player", 2)
    assert previous.cubeful_equity == pytest.approx(-current.optimal_equity, abs=2e-6)


def test_certain_gammon_settles_cube_and_checker_views(engines):
    _, ridge = engines
    centered = ridge.cube_action(CERTAIN_GAMMON, 1, "centered")
    owned = ridge.cube_action(CERTAIN_GAMMON, 2, "opponent")
    assert (centered.cubeless_equity, centered.optimal_equity) == (2., 1.)
    assert (owned.cubeless_equity, owned.optimal_equity) == (2., 2.)
    post = flip_board(CERTAIN_GAMMON)
    scalar = ridge.checker_play(GAMMON_PARENT, 1, 4, 2, "player")
    bulk = batch_checker_play([dict(board=GAMMON_PARENT, die1=1, die2=4, cube_owner="player", cube_value=2)],
                              weights=WeightConfig.from_model("stage11r"), cube_vig="ridge")[0]
    for plays in (scalar, bulk):
        move = next(m for m in plays.moves if m.board == post)
        assert (move.cubeless_equity, move.equity) == (-2., -2.)


@pytest.fixture(scope="module")
def branch():
    return BgBotAnalyzer(weights=WeightConfig.from_model("stage11r"), eval_level="1ply",
                         cube_vig="branch_net")


def test_branch_golden_inputs_and_model_isolation(engines, branch):
    # Evaluated independently with the refreshed five-epoch Python winner
    # d6f350e6bfc2ffa08820c533cc27a9b7c910c515b047b442395b43032ed70c29.
    janowski, ridge = engines
    expected = [
        (janowski, (.55487323, .56241727), "Double/Take"),
        (branch, (.60966670, .60169580), "No Double"),
        (ridge, (.59484136, .57187000), "No Double"),
        (branch, (.60966670, .60169580), "No Double"),
        (janowski, (.55487323, .56241727), "Double/Take"),
    ]
    for engine, pair, action in expected:
        result = engine.cube_action(CONTACT)
        assert (result.equity_nd, result.equity_dt) == pytest.approx(pair, abs=2e-6)
        assert result.cubeless_equity == pytest.approx(.38807486, abs=2e-6)
        assert result.optimal_action == action
    race = branch.cube_action(RACE, 2, "opponent")
    assert race.cubeless_equity == pytest.approx(1.93687177, abs=2e-6)
    assert race.optimal_equity == pytest.approx(1.93105808, abs=2e-6)
    assert not race.should_double
    centered = branch.cube_action(CERTAIN_GAMMON)
    assert (centered.cubeless_equity, centered.optimal_equity) == (2., 1.)


def test_branch_post_move_and_checker_use_their_own_cubeless_anchors(branch):
    # This 6-3 changes network selection. Both views receive the same
    # canonical vig (signed to the mover), added to their own cubeless equity.
    board = flip_board(NEXT_ROLLER)
    pre = dict(board=NEXT_ROLLER, cube_owner="player", cube_value=2)
    post = dict(board=board, cube_owner="opponent", cube_value=2)
    checker = dict(board=PARENT_CHANGED_ROUTE, die1=3, die2=6, cube_owner="opponent", cube_value=2)
    kwargs = dict(weights=WeightConfig.from_model("stage11r"), cube_vig="branch_net")
    for c in (branch.cube_action(**pre), batch_cube_action([pre], **kwargs)[0]):
        assert c.is_beaver and not c.should_double
        assert (c.cubeless_equity, c.equity_nd, c.equity_dt, c.optimal_equity) == pytest.approx(
            (-.41217667, -.25645046, -2.54794656, -.25645046), abs=2e-6)
    for p in (branch.post_move_analytics(**post), batch_post_move_evaluate([post], **kwargs)[0]):
        assert (p.cubeless_equity, p.cubeful_equity) == pytest.approx((.41217667, .25645046), abs=2e-6)
    for plays in (branch.checker_play(**checker), batch_checker_play([checker], **kwargs)[0]):
        m = next(play for play in plays.moves if play.board == board)
        assert (m.cubeless_equity, m.equity) == pytest.approx((.48030368, .32457748), abs=2e-6)
        assert m.equity - m.cubeless_equity == pytest.approx(-.15572620, abs=2e-6)


def test_branch_bearoff_uses_database_for_scalar_and_batch(branch):
    board = [0,1,0,2,3,4,4,0,0,0,0,0,0,0,0,0,0,0,0,-6,-3,-2,-2,0,0,0]
    parent = [0,0,0,2,3,4,6,0,0,0,0,0,0,0,0,0,0,0,0,-4,-4,-3,-2,0,-1,0]
    pre = dict(board=board, cube_value=4, cube_owner="player")
    post = dict(board=flip_board(board), cube_value=4, cube_owner="opponent")
    checker = dict(board=parent, die1=5, die2=4, cube_value=4, cube_owner="opponent")
    kwargs = dict(weights=WeightConfig.from_model("stage11r"), cube_vig="branch_net")
    for c in (branch.cube_action(**pre), batch_cube_action([pre], **kwargs)[0]):
        assert (c.cubeless_equity, c.equity_nd, c.equity_dt) == pytest.approx(
            (.29387474, .53567188, .36833708), abs=2e-6)
    for p in (branch.post_move_analytics(**post), batch_post_move_evaluate([post], **kwargs)[0]):
        assert (p.cubeless_equity, p.cubeful_equity) == pytest.approx((-.29387474, -.53567188), abs=2e-6)
    for result in (branch.checker_play(**checker), batch_checker_play([checker], **kwargs)[0]):
        played = next(m for m in result.moves if m.board == post["board"])
        assert (played.cubeless_equity, played.equity) == pytest.approx((-.29387480, -.53567194), abs=2e-6)


@pytest.mark.parametrize("settings", [dict(away1=4, away2=3), dict(max_cube_value=2),
                                      dict(jacoby=False), dict(beaver=False)])
def test_ridge_retains_original_rule_fallback(engines, settings):
    original, ridge = engines
    assert ridge.cube_action(CONTACT, **settings) == original.cube_action(CONTACT, **settings)


@pytest.mark.parametrize("rules", [dict(), dict(jacoby=False, beaver=False), dict(away1=3, away2=7)])
def test_branch_explicit_cube_limit_uses_existing_capped_model(engines, branch, rules):
    janowski, _ = engines
    assert branch.cube_action(CONTACT, max_cube_value=2, **rules) == janowski.cube_action(
        CONTACT, max_cube_value=2, **rules)


def test_explicit_cube_life_overrides_branch_net_at_a_match_score():
    import bgbot_cpp as native

    weights = WeightConfig.from_model("stage11r")
    args = (CONTACT, 1, native.CubeOwner.CENTERED, weights.strategy_type, weights.weight_paths_list,
            weights.hidden_sizes_list)
    def with_override(mode):
        engine = BgBotAnalyzer(eval_level="1ply", weights=weights, cubeful=False, cube_vig=mode)
        return native.evaluate_cube_decision_unified(*args, away1=2, away2=4, cube_x_override=.45,
                                                     loaded_strategy=engine._analyzer._strategy_1ply)
    assert with_override("branch_net") == with_override("janowski")


@pytest.mark.parametrize("away,jacoby,beaver,cl,nd,ordinary_take", [
    ((0, 0), True,  True,  -.05163743, -.07913403, -.49696455),
    ((0, 0), True,  False, -.05163743, -.07913403, -.49696455),
    ((0, 0), False, True,  -.05163743, -.08694175, -.49696455),
    ((0, 0), False, False, -.05163743, -.08694175, -.49696455),
    ((2, 4), False, False,  .04450946, -.45015404, -1.92627704),
    ((5, 3), False, False, -.10270086,  .00146451, -.24131794),
    ((3, 7), False, False, -.04539998, -.29598245, -1.72882664),
])
def test_branch_transfers_both_branches_and_flips_score(branch, away, jacoby, beaver, cl, nd, ordinary_take):
    # Frozen occurrence large-test/920/turn/1/cube. The two mixed unlimited
    # settings independently exercise the Jacoby settlement and beaver response.
    board = [0,-2,0,0,0,0,5,0,3,0,0,0,-5,5,0,0,0,-2,0,-4,0,0,-2,0,2,0]
    rules = dict(jacoby=jacoby, beaver=beaver)
    pre = dict(board=board, away1=away[0], away2=away[1])
    post = dict(board=flip_board(board), away1=away[1], away2=away[0])
    bulk = dict(weights=WeightConfig.from_model("stage11r"), cube_vig="branch_net", **rules)
    take = 2 * ordinary_take if beaver else ordinary_take
    for result in (branch.cube_action(**pre, **rules), batch_cube_action([pre], **bulk)[0]):
        assert (result.cubeless_equity, result.equity_nd, result.equity_dt, result.optimal_equity) == pytest.approx(
            (cl, nd, take, nd), abs=3e-6)
        assert result.is_beaver == beaver
        assert not result.should_double and result.should_take
    for result in (branch.post_move_analytics(**post, **rules), batch_post_move_evaluate([post], **bulk)[0]):
        assert (result.cubeless_equity, result.cubeful_equity) == pytest.approx((-cl, -nd), abs=3e-6)


def test_branch_applies_match_vig_to_selected_checker_network(branch):
    # Frozen occurrence large-test/1141/turn/19/cube. Its predecessor changes
    # checker network, so its cubeless anchor differs from the flipped cube view.
    board = flip_board(NEXT_ROLLER)
    checker = dict(board=PARENT_CHANGED_ROUTE, die1=3, die2=6, cube_owner="opponent", cube_value=2,
                   away1=3, away2=5)
    bulk = dict(weights=WeightConfig.from_model("stage11r"), cube_vig="branch_net")
    for result in (branch.checker_play(**checker), batch_checker_play([checker], **bulk)[0]):
        move = next(m for m in result.moves if m.board == board)
        assert abs(move.cubeless_equity - .33497900) > 1e-3
        assert move.equity - move.cubeless_equity == pytest.approx(-.33822465, abs=3e-6)


@pytest.mark.parametrize("settings", [dict(away1=1, away2=3, is_crawford=True),
                                      dict(away1=2, away2=4, cube_value=2, cube_owner="player")])
def test_branch_dead_match_cube_has_zero_vig(branch, settings):
    result = branch.cube_action(CONTACT, **settings)
    assert not result.should_double
    assert result.equity_nd == pytest.approx(result.cubeless_equity, abs=2e-6)
    assert result.optimal_equity == result.equity_nd


def test_certain_gammon_can_be_too_good_after_crawford(branch):
    import bgbot_cpp as native

    position = dict(board=CERTAIN_GAMMON, away1=3, away2=1)
    expected = native.mwc2eq(native.get_met_after(3, 1, 2, True, False), 3, 1, 1, False)
    result = branch.cube_action(**position)
    assert expected > 1 and not result.should_double
    assert (result.cubeless_equity, result.equity_nd, result.optimal_equity) == pytest.approx((expected,) * 3)


@pytest.mark.parametrize("rules", [dict(jacoby=False, beaver=True), dict(away1=5, away2=3)])
def test_branch_settles_terminal_checker_before_cube_action(branch, rules):
    import bgbot_cpp as native

    ended = [0] * 26
    ended[24] = -15
    before = ended.copy()
    before[1] = 1
    expected = 2.
    if "away1" in rules:
        mwc = native.get_met_after(5, 3, 2, True, False)
        expected = native.mwc2eq(mwc, 5, 3, 1, False)
    settings = {k: v for k, v in rules.items() if k in ("away1", "away2")}
    bulk = dict(weights=WeightConfig.from_model("stage11r"), cube_vig="branch_net",
                **{k: v for k, v in rules.items() if k not in settings})
    post = branch.post_move_analytics(ended, **rules)
    batch_post = batch_post_move_evaluate([dict(board=ended, **settings)], **bulk)[0]
    for result in (post, batch_post):
        assert (result.cubeless_equity, result.cubeful_equity) == pytest.approx((expected, expected), abs=3e-6)
    checker = dict(board=before, die1=1, die2=3)
    for plays in (branch.checker_play(**checker, **rules), batch_checker_play([checker | settings], **bulk)[0]):
        move, = plays.moves
        assert move.board == ended
        assert (move.cubeless_equity, move.equity) == pytest.approx((expected, expected), abs=3e-6)


def test_mixed_batch_applies_each_rows_rules(branch):
    rows = [dict(board=CONTACT, away1=4, away2=3), dict(board=CONTACT)]
    results = batch_cube_action(rows, weights=WeightConfig.from_model("stage11r"), cube_vig="branch_net")
    for row, result in zip(rows, results, strict=True):
        scalar = branch.cube_action(**row)
        assert (result.equity_nd, result.equity_dt, result.optimal_equity) == pytest.approx(
            (scalar.equity_nd, scalar.equity_dt, scalar.optimal_equity), abs=2e-6)


def test_unknown_cube_vig_is_rejected():
    with pytest.raises(ValueError, match="cube_vig"):
        BgBotAnalyzer(eval_level="1ply", cube_vig="unknown")


@pytest.mark.parametrize("option", ["ridge", "branch_net"])
def test_fitted_models_require_s11(option):
    with pytest.raises(ValueError, match="S11"):
        BgBotAnalyzer(weights=WeightConfig.from_model("stage10"), cube_vig=option)


@pytest.mark.parametrize("option,branches", [
    ("janowski", (0.54692906, 0.55084115)),
    ("ridge", (0.59444785, 0.56732136)),
    ("branch_net", (0.61481136, 0.58843952)),
])
def test_search_and_full_opening_stratum_use_selected_leaves(option, branches):
    options = dict(weights=WeightConfig.from_model("stage11r"), cube_vig=option, parallel_threads=1)
    tree = BgBotAnalyzer(eval_level="2ply", **options).cube_action(CONTACT)
    # With all 36 ordered rolls and one turn, truncation reproduces the 2P branches.
    rollout = BgBotAnalyzer(eval_level="rollout", n_trials=36, truncation_depth=1,
                            decision_ply=1, truncation_ply=1, **options).cube_action(CONTACT)
    for result in (tree, rollout):
        assert (result.equity_nd, result.equity_dt) == pytest.approx(branches, abs=2e-5)


def test_match_search_and_truncated_rollout_use_transferred_leaves():
    options = dict(weights=WeightConfig.from_model("stage11r"), cube_vig="branch_net", parallel_threads=1)
    position = dict(board=RACE, cube_value=2, cube_owner="opponent", away1=5, away2=3)
    tree = BgBotAnalyzer(eval_level="2ply", **options).cube_action(**position)
    rollout = BgBotAnalyzer(eval_level="rollout", n_trials=36, truncation_depth=1,
                            decision_ply=1, truncation_ply=1, **options).cube_action(**position)
    for result in (tree, rollout):
        assert (result.equity_nd, result.equity_dt) == pytest.approx((2.37296605, 3.83197761), abs=2e-5)
    post = dict(board=flip_board(RACE), cube_value=2, cube_owner="player", away1=3, away2=5)
    scalar = BgBotAnalyzer(eval_level="2ply", **options).post_move_analytics(**post)
    batch = batch_post_move_evaluate([post], eval_level="2ply", weights=options["weights"], cube_vig="branch_net")[0]
    for result in (scalar, batch):
        assert (result.cubeful_equity, result.cubeless_equity) == pytest.approx(
            (-tree.optimal_equity, -tree.cubeless_equity), abs=2e-5)
