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

from bgsage import (BgBotAnalyzer, TrialEvalConfig, WeightConfig, batch_cube_action, batch_checker_play,
                    batch_post_move_evaluate, flip_board)

CONTACT = [0,-1,0,0,3,-2,3,3,2,0,2,0,0,0,0,0,2,-1,-1,-2,-2,-3,-2,0,-1,0]
RACE = [0,6,0,1,0,0,0,0,0,0,0,0,-2,0,-2,0,0,0,-1,-5,-5,0,0,0,0,0]
CERTAIN_GAMMON = [0,1,0,0,0,0,0,0,0,0,0,-1,-5,0,-1,0,0,-2,0,-2,0,0,-1,0,-3,0]
GAMMON_PARENT = [0,3,0,1,0,0,2,0,2,0,0,0,0,4,2,1,0,0,0,0,0,0,0,0,-1,0]
PARENT_CHANGED_ROUTE = [0,-2,2,2,2,-3,3,4,0,0,0,0,-2,0,0,0,1,-2,0,-3,-2,-1,0,0,0,1]
NEXT_ROLLER = [0,0,0,0,1,2,3,0,2,-2,0,0,0,2,0,0,0,0,-4,-3,3,-2,-2,-2,2,0]
BEAVER_BOARD = [0,0,-1,0,0,2,5,2,0,0,0,0,-3,3,0,0,0,-2,0,-2,-2,-3,-2,1,2,0]


@pytest.fixture(scope="module")
def engines():
    weights = WeightConfig.from_model("stage11r")
    return (BgBotAnalyzer(weights=weights, eval_level="1ply", cubeful=True, cube_vig="janowski"),
            BgBotAnalyzer(weights=weights, eval_level="1ply", cubeful=True, cube_vig="ridge"))


def test_calibrated_cube_life_and_frozen_residual_basis():
    import bgbot_cpp as native

    for pp, op, expected in ((0, 0, 0), (0, 15, .211626021), (12, 18, .423252042),
                             (20, 30, .502236633), (30, 40, .581221225), (40, 55, .633781149),
                             (58, 62, .686341074), (60, 90, .713363714), (80, 100, .740386354),
                             (100, 240, .740386354)):
        mean = (pp + op) / 2
        for a, b in ((pp, op), (op, pp)):
            assert native.cube_efficiency([], False, a, b) == pytest.approx(.758706102, abs=1e-7)
            assert native.cube_efficiency([], True, a, b) == pytest.approx(expected, abs=1e-7)
            for race in (False, True):
                original = min(.70, max(.60, .55 + .00125 * mean)) if race else .68
                assert native.fitted_reference_cube_life(race, a, b) == pytest.approx(original, abs=1e-7)
                assert native.cube_efficiency([], race, a, b, is_match=True) == pytest.approx(original, abs=1e-7)


@pytest.mark.parametrize("board", [CONTACT, RACE])
@pytest.mark.parametrize("rules", [dict(), dict(jacoby=False, beaver=False), dict(max_cube_value=2),
                                   dict(away1=2, away2=4), dict(away1=5, away2=3, max_cube_value=4),
                                   dict(away1=1, away2=3, is_crawford=True)])
def test_automatic_janowski_matches_calibrated_index_for_board_and_rules(engines, board, rules):
    import bgbot_cpp as native

    weights = WeightConfig.from_model("stage11r")
    base = engines[0]._analyzer._inner._strategy_1ply
    args = (board, 1, native.CubeOwner.CENTERED, weights.strategy_type, weights.weight_paths_list,
            weights.hidden_sizes_list)
    x = native.cube_efficiency([], native.is_race(board), *native.pip_counts(board), is_match=bool(rules.get('away1')))
    implicit = native.evaluate_cube_decision_unified(*args, loaded_strategy=base, **rules)
    assert implicit == native.evaluate_cube_decision_unified(*args, loaded_strategy=base, cube_x_override=x, **rules)
    # The probabilities-only API has no board. Its implicit x is the regular contact index.
    if board == CONTACT and 'max_cube_value' not in rules and 'beaver' not in rules:
        raw = native.cube_decision_1ply(implicit['probs'], **rules)
        assert (raw.equity_nd, raw.equity_dt) == (implicit['equity_nd'], implicit['equity_dt'])


def test_selects_frozen_ridge_branches(engines):
    original, ridge = engines
    default = original.cube_action(CONTACT)
    candidate = ridge.cube_action(CONTACT)
    assert default.optimal_action == "No Double"
    assert (default.equity_nd, default.equity_dt) == pytest.approx((.57611203, .53767896), abs=2e-5)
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


@pytest.mark.parametrize("home", [
    [2, 0, 0],      # Both checkers on the ace bear off on every roll.
    [-1, -1, 1],    # A lone checker on 3 can hit either blot on its way off.
    [0, -2, 1],     # A made 2-point blocks double ones.
    [1, 1, -1],     # A legal 2/1 1/off leaves one checker behind.
    [0, 0, 0, 1],   # A lone checker on 4 cannot finish on 2-1.
])
def test_branch_certain_bearoff_matches_every_legal_move(branch, home):
    from bgsage import check_game_over, possible_moves

    board = [0] * 26
    board[1:1 + len(home)] = home
    board[20] = -15 - sum(min(0, n) for n in home)
    outcomes = {check_game_over(end) for d1 in range(1, 7) for d2 in range(1, d1 + 1)
                for end in possible_moves(board, d1, d2)}
    award = max(outcomes)
    result = branch.cube_action(board, cube_value=2, cube_owner="opponent")
    if 0 in outcomes:
        assert result.cubeless_equity < award
    else:
        assert (result.cubeless_equity, result.optimal_equity) == (award, award)


def test_branch_golden_inputs_and_model_isolation(engines, branch):
    # Evaluated independently with the refreshed five-epoch Python winner
    # d6f350e6bfc2ffa08820c533cc27a9b7c910c515b047b442395b43032ed70c29.
    janowski, ridge = engines
    expected = [
        (janowski, (.57611203, .53767896), "No Double"),
        (branch, (.60966670, .60169580), "No Double"),
        (ridge, (.59484136, .57187000), "No Double"),
        (branch, (.60966670, .60169580), "No Double"),
        (janowski, (.57611203, .53767896), "No Double"),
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


def test_branch_scalar_checker_preserves_forced_dance(branch):
    board = [0] * 26
    board[25], board[8] = 1, 14
    board[19:25] = [-2, -2, -2, -2, -2, -5]
    rules = dict(cube_value=2, cube_owner="opponent", away1=5, away2=3, max_cube_value=4)
    play = branch.checker_play(board, 2, 5, force_boards=[board, NEXT_ROLLER], **rules)
    after = branch.post_move_analytics(board, **rules)
    assert [m.board for m in play.moves] == [board]
    move = play.moves[0]
    assert move.equity_diff == 0
    assert move.probs == after.probs
    assert (move.cubeless_equity, move.equity) == (after.cubeless_equity, after.cubeful_equity)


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
    import bgbot_cpp as native

    original, ridge = engines
    weights = WeightConfig.from_model("stage11r")
    base = original._analyzer._inner._strategy_1ply
    args = (CONTACT, 1, native.CubeOwner.CENTERED, weights.strategy_type, weights.weight_paths_list,
            weights.hidden_sizes_list)
    fixed = native.evaluate_cube_decision_unified(*args, cube_x_override=.68, loaded_strategy=base, **settings)
    result = ridge.cube_action(CONTACT, **settings)
    for field in ("equity_nd", "equity_dt", "equity_dp", "optimal_equity", "should_double", "should_take", "is_beaver"):
        assert getattr(result, field) == fixed[field]


def test_ridge_two_ply_post_move_keeps_its_frozen_interpolation():
    import bgbot_cpp as native

    weights = WeightConfig.from_model("stage11r")
    rules = dict(away1=2, away2=4, jacoby=False, beaver=False)
    result = BgBotAnalyzer(weights=weights, eval_level="2ply", cube_vig="ridge").post_move_analytics(CONTACT, **rules)
    expected = native.post_move_cubeful_equity_1ply(CONTACT, result.probs.to_list(), cube_x_override=.68, **rules)
    assert result.cubeful_equity == expected


@pytest.mark.parametrize("rules", [dict(), dict(jacoby=False, beaver=False), dict(away1=3, away2=7)])
def test_live_capped_branch_uses_selected_model(engines, branch, rules):
    janowski, _ = engines
    old = janowski.cube_action(CONTACT, max_cube_value=4, **rules)
    new = branch.cube_action(CONTACT, max_cube_value=4, **rules)
    assert old.probs == new.probs
    assert abs(new.equity_nd - old.equity_nd) > 1e-4


def fixed_stake_payout(probs, stake, away, root, crawford=False):
    """Settle the six exclusive outcomes, then normalize at the original stake."""
    import bgbot_cpp as native

    win, gw, bw, gl, bl = probs.to_list()
    outcomes = [(1, win - gw), (2, gw - bw), (3, bw), (-1, 1 - win - gl), (-2, gl - bl), (-3, bl)]
    if away == (0, 0):
        return sum(award * probability for award, probability in outcomes) * stake / root
    def after(points):
        return native.get_met_after(*away, abs(points), points > 0, crawford)
    mwc = sum(probability * after(award * stake) for award, probability in outcomes)
    won, lost = after(root), after(-root)
    return (2 * mwc - won - lost) / (won - lost)


@pytest.mark.parametrize("away,crawford", [((0, 0), False), ((5, 3), False), ((3, 7), False),
                                             ((1, 5), True)])
def test_frozen_cube_and_final_accepted_double_settle_six_outcomes(branch, away, crawford):
    weights = WeightConfig.from_model("stage11r")
    rules = dict(away1=away[0], away2=away[1], is_crawford=crawford)
    cases = [dict(board=CONTACT, cube_value=2, cube_owner="player", max_cube_value=2, **rules),
             dict(board=CONTACT, cube_value=1, cube_owner="centered", max_cube_value=2, **rules)]
    batch = batch_cube_action(cases, weights=weights, cube_vig="branch_net")
    for case, bulk in zip(cases, batch, strict=True):
        root = case['cube_value']
        for result in (branch.cube_action(**case), bulk):
            cl = fixed_stake_payout(result.probs, root, away, root, crawford)
            assert result.cubeless_equity == pytest.approx(cl, abs=3e-6)
            assert result.equity_dp == pytest.approx(1., abs=2e-6)
            assert not result.is_beaver
            if root == case['max_cube_value']:
                assert not result.should_double and result.should_take
                assert (result.equity_nd, result.equity_dt, result.optimal_equity) == pytest.approx((cl,) * 3, abs=3e-6)
            elif not crawford:
                # The taken cube is dead. Its gammon prices use the doubled
                # stake; the public equity still uses the single original stake.
                dt = fixed_stake_payout(result.probs, 2 * root, away, root)
                assert result.equity_dt == pytest.approx(dt, abs=3e-6)
                assert result.optimal_equity == pytest.approx(max(result.equity_nd, min(dt, 1.)), abs=3e-6)
            else:
                assert not result.should_double
                assert result.optimal_equity == pytest.approx(cl, abs=3e-6)


def test_internal_cubeless_cap_still_counts_gammons():
    import bgbot_cpp as native

    weights = WeightConfig.from_model('stage11r')
    engine = BgBotAnalyzer(eval_level='1ply', weights=weights, cubeful=False, cube_vig='branch_net')
    r = native.evaluate_cube_decision_unified(CERTAIN_GAMMON, 1, native.CubeOwner.CENTERED,
        weights.strategy_type, weights.weight_paths_list, weights.hidden_sizes_list,
        max_cube_value=1, jacoby=True, beaver=True, loaded_strategy=engine._analyzer._strategy_1ply)
    # This internal rollout convention disables the cube from the outset.
    p, gw, bw, gl, bl = r['probs']
    eq = 2*p - 1 + gw + bw - gl - bl
    assert eq > 1.9
    assert not r['is_beaver'] and not r['should_double']
    assert (r['equity_nd'], r['equity_dt'], r['optimal_equity']) == pytest.approx((eq,) * 3, abs=3e-6)


@pytest.mark.parametrize("jacoby", [True, False])
@pytest.mark.parametrize("accept_beaver", [True, False])
def test_final_stake_beaver_compares_ordinary_take_and_cubeless_award(branch, jacoby, accept_beaver):
    board = BEAVER_BOARD if accept_beaver else flip_board(CONTACT)
    root = 2
    state = dict(board=board, cube_value=root, cube_owner="player", jacoby=jacoby)
    for cap in (2 * root, 4 * root):
        take = branch.cube_action(**state, max_cube_value=cap, beaver=False)
        response = branch.cube_action(**state, max_cube_value=cap, beaver=True)
        assert not take.is_beaver
        assert response.equity_nd == pytest.approx(take.equity_nd, abs=2e-6)
        if cap == 2 * root:
            assert not response.is_beaver
            assert response.equity_dt == pytest.approx(2 * take.cubeless_equity, abs=2e-6)
        else:
            dead_beaver = fixed_stake_payout(take.probs, cap, (0, 0), root)
            assert (dead_beaver < take.equity_dt) == accept_beaver
            assert response.is_beaver == accept_beaver
            assert response.equity_dt == pytest.approx(min(take.equity_dt, dead_beaver), abs=2e-6)


@pytest.mark.parametrize("jacoby", [True, False])
def test_certain_gammon_under_capped_centered_jacoby(branch, jacoby):
    cube = branch.cube_action(CERTAIN_GAMMON, max_cube_value=2, jacoby=jacoby, beaver=True)
    assert (cube.cubeless_equity, cube.equity_nd, cube.equity_dt, cube.optimal_equity) == pytest.approx(
        (2., 1. if jacoby else 2., 4., 1. if jacoby else 2.), abs=2e-6)
    assert not cube.is_beaver


@pytest.mark.parametrize('owner', ['centered', 'player', 'opponent'])
@pytest.mark.parametrize('jacoby', [False, True])
def test_last_turn_no_double_uses_dead_take_cash_points(branch, owner, jacoby):
    # At one remaining double, a live-cube cash occurs when two times
    # ordinary cubeless equity equals the pass award of one root stake.
    root = 1 if owner == 'centered' else 2
    position = dict(board=CONTACT, cube_value=root, cube_owner=owner, jacoby=jacoby, beaver=False)
    base = branch.cube_action(**position)
    limited = branch.cube_action(**position, max_cube_value=2 * root)
    win, gw, bw, gl, bl = base.probs.to_list()
    w, loss = 1 + (gw + bw) / win, 1 + (gl + bl) / (1 - win)
    take, cash = (loss - .5) / (w + loss), (loss + .5) / (w + loss)
    forever_take, forever_cash = (loss - .5) / (w + loss + .5), (loss + 1.) / (w + loss + .5)
    def live(take, cash):
        points = [(0., -loss)]
        if owner != 'player': points.append((take, -1.))
        if owner != 'opponent': points.append((cash, 1.))
        points.append((1., w))
        for (left, low), (right, high) in zip(points, points[1:]):
            if win <= right:
                value = low + (high - low) * (win - left) / (right - left)
                return min(1., max(-1., value)) if owner == 'centered' and jacoby else value
    # CONTACT has contact cube life .68; dead equity is the same under both caps.
    expected = base.equity_nd + .68 * (live(take, cash) - live(forever_take, forever_cash))
    if owner == 'player': expected = max(base.cubeless_equity, expected)
    if owner == 'opponent': expected = min(base.cubeless_equity, expected)
    if owner == 'centered' and jacoby: expected = min(1., max(-1., expected))
    assert limited.equity_nd == pytest.approx(expected, abs=3e-6)


def test_irrelevant_match_cap_and_distant_unlimited_cap(branch):
    for settings, cap in [(dict(away1=3, away2=7), 8), (dict(jacoby=False, beaver=True), 1 << 20)]:
        unbounded = branch.cube_action(CONTACT, **settings)
        limited = branch.cube_action(CONTACT, **settings, max_cube_value=cap)
        assert (limited.equity_nd, limited.equity_dt, limited.optimal_equity) == pytest.approx(
            (unbounded.equity_nd, unbounded.equity_dt, unbounded.optimal_equity), abs=4e-6)
        assert limited.optimal_action == unbounded.optimal_action


def test_mixed_cube_caps_are_evaluated_per_batch_row(branch):
    rows = [dict(board=CONTACT, cube_value=2, cube_owner='player', max_cube_value=cap)
            for cap in (2, 4, 8, 0)]
    weights = WeightConfig.from_model('stage11r')
    batch = batch_cube_action(rows, weights=weights, cube_vig='branch_net', max_cube_value=16, n_threads=2)
    for row, actual in zip(rows, batch, strict=True):
        expected = branch.cube_action(**row)
        assert (actual.equity_nd, actual.equity_dt, actual.optimal_equity) == pytest.approx(
            (expected.equity_nd, expected.equity_dt, expected.optimal_equity), abs=3e-6)
    assert branch.cube_action(**rows[0]).optimal_equity != pytest.approx(batch[-1].optimal_equity, abs=1e-4)
    post = [dict(board=flip_board(CONTACT), cube_value=2, cube_owner='opponent', max_cube_value=cap)
            for cap in (2, 4, 8, 0)]
    parents = [dict(board=PARENT_CHANGED_ROUTE, cube_value=2, cube_owner='opponent', die1=3, die2=6,
                    max_cube_value=r['max_cube_value']) for r in post]
    common = dict(weights=weights, cube_vig='branch_net', max_cube_value=16, n_threads=2)
    for r, result in zip(post, batch_post_move_evaluate(post, **common), strict=True):
        scalar = branch.post_move_analytics(**r)
        assert result.cubeful_equity == pytest.approx(scalar.cubeful_equity, abs=3e-6)
    for r, result in zip(parents, batch_checker_play(parents, **common), strict=True):
        scalar = {tuple(m.board): m.equity for m in branch.checker_play(**r).moves}
        assert {tuple(m.board): m.equity for m in result.moves} == pytest.approx(scalar, abs=3e-6)


@pytest.mark.parametrize('away', [(2, 4), (4, 2), (3, 7)])
def test_match_last_double_prices_capped_live_chances_from_settlements(engines, branch, away):
    import bgbot_cpp as native

    janowski, _ = engines
    settings = dict(away1=away[0], away2=away[1])
    base = branch.cube_action(CONTACT, **settings)
    plain = janowski.cube_action(CONTACT, **settings)
    limited = branch.cube_action(CONTACT, max_cube_value=2, **settings)
    p, gw, bw, gl, bl = base.probs.to_list()
    wins = ((p-gw)/p, (gw-bw)/p, bw/p)
    losses = ((1-p-gl)/(1-p), (gl-bl)/(1-p), bl/(1-p))

    def payoff(n):
        return native.get_met_after(*away, abs(n), n > 0, False)
    def average(n, probabilities):
        return sum(q * payoff(k*n) for k,q in enumerate(probabilities, 1))

    # At the limit after a take, MWC is linear in win probability. Its
    # crossings with the two pass MWCs give both cash/take thresholds.
    w2, l2 = average(2, wins), average(-2, losses)
    tp = (payoff(-1)-l2)/(w2-l2)
    cp = (payoff(1)-l2)/(w2-l2)
    points = [(0., average(-1, losses)), (tp, payoff(-1)), (cp, payoff(1)), (1., average(1, wins))]
    for (left, low), (right, high) in zip(points, points[1:]):
        if p <= right:
            live_mwc = low + (high-low)*(p-left)/(right-left)
            break
    cl = fixed_stake_payout(base.probs, 1, away, 1)
    live = (2 * live_mwc - payoff(1) - payoff(-1)) / (payoff(1) - payoff(-1))
    expected = base.equity_nd + (.32 * cl + .68 * live) - plain.equity_nd
    assert limited.equity_nd == pytest.approx(expected, abs=4e-6)


def test_finite_cap_reaches_two_ply_and_rollout_leaves():
    options = dict(weights=WeightConfig.from_model('stage11r'), cube_vig='branch_net', parallel_threads=1)
    pos = dict(board=RACE, cube_value=2, cube_owner='opponent', away1=5, away2=3, max_cube_value=4)
    tree = BgBotAnalyzer(eval_level='2ply', **options).cube_action(**pos)
    rollout = BgBotAnalyzer(eval_level='rollout', n_trials=36, truncation_depth=1,
                            decision_ply=1, truncation_ply=1, **options).cube_action(**pos)
    assert (rollout.equity_nd, rollout.equity_dt) == pytest.approx((tree.equity_nd, tree.equity_dt), abs=3e-5)


@pytest.mark.parametrize('board,stake,owner,cap,beavers', [
    (BEAVER_BOARD, 2, 'player', 8, True),
    (BEAVER_BOARD, 2, 'player', 4, False),
    (CERTAIN_GAMMON, 1, 'centered', 2, False),
])
def test_rollout_settles_final_stake_beaver_and_gammon(board, stake, owner, cap, beavers):
    options = dict(weights=WeightConfig.from_model('stage11r'), cube_vig='branch_net', parallel_threads=1)
    rules = dict(board=board, cube_value=stake, cube_owner=owner, max_cube_value=cap)
    tree = BgBotAnalyzer(eval_level='2ply', **options).cube_action(**rules)
    rollout = BgBotAnalyzer(eval_level='rollout', n_trials=36, truncation_depth=1,
                            decision_ply=1, truncation_ply=1, **options).cube_action(**rules)
    for result in (tree, rollout):
        assert result.is_beaver == beavers
        if board == CERTAIN_GAMMON:
            assert (result.equity_nd, result.equity_dt) == pytest.approx((1., 4.), abs=3e-5)
        else:
            assert result.equity_dt == pytest.approx((cap / stake) * result.cubeless_equity, abs=3e-5)
    assert (rollout.equity_nd, rollout.equity_dt) == pytest.approx((tree.equity_nd, tree.equity_dt), abs=3e-5)


def test_last_double_settles_each_searches_selected_checker_plays(branch):
    # The public checker API uses the parent's NN. On this unpinned contact
    # position 2P search ranks each candidate with the endpoint's NN. Ten of
    # the 21 rolls then choose a different play under the shared ND-first policy.
    rules = dict(cube_value=1, cube_owner='centered', max_cube_value=2, jacoby=True)
    options = dict(weights=WeightConfig.from_model('stage11r'), cube_vig='branch_net', parallel_threads=1)
    tree = BgBotAnalyzer(eval_level='2ply', **options).cube_action(BEAVER_BOARD, **rules, incl_2ply_details=True)
    rollout = BgBotAnalyzer(eval_level='rollout', n_trials=36, truncation_depth=1,
                            decision_ply=1, truncation_ply=1, **options).cube_action(BEAVER_BOARD, **rules)
    recorded = {tuple(sorted([r['die1'], r['die2']])): r['checkers'] for r in tree.details['nd']}
    sums = [0., 0.]
    differences = 0
    for d1 in range(1, 7):
        for d2 in range(d1, 7):
            moves = branch.checker_play(BEAVER_BOARD, d1, d2, **rules).moves
            endpoints = [branch.post_move_analytics(m.board, **rules) for m in moves]
            boards = []
            for index, equity in enumerate(([e.cubeful_equity for e in endpoints], [m.equity for m in moves])):
                best = max(equity)
                choices = [i for i, cf in enumerate(equity) if cf >= best - 1e-6]
                chosen = max(choices, key=lambda i: (endpoints if index == 0 else moves)[i].cubeless_equity)
                boards.append(moves[chosen].board)
                # Ordinary accept reaches the cap; score the six outcomes on
                # the selected board at twice the current stake.
                payout = fixed_stake_payout(endpoints[chosen].probs, 2, (0, 0), 1)
                sums[index] += payout * (1 if d1 == d2 else 2) / 36
            assert boards[0] == recorded[d1, d2]
            differences += boards[0] != boards[1]
    assert differences > 0
    assert (tree.equity_dt, rollout.equity_dt) == pytest.approx(sums, abs=3e-5)


def test_capped_checker_vig_changes_sign_and_preserves_parent_network(branch):
    options = dict(weights=WeightConfig.from_model("stage11r"), cube_vig="branch_net")
    cap = 4
    pre = dict(board=NEXT_ROLLER, cube_value=2, cube_owner="player", away1=5, away2=3)
    post = dict(board=flip_board(NEXT_ROLLER), cube_value=2, cube_owner="opponent", away1=3, away2=5)
    parent = dict(post, board=PARENT_CHANGED_ROUTE, die1=3, die2=6)
    cube = branch.cube_action(**pre, max_cube_value=cap)
    vig = cube.optimal_equity - cube.cubeless_equity
    for result in (branch.post_move_analytics(**post, max_cube_value=cap),
                   batch_post_move_evaluate([post], **options, max_cube_value=cap)[0]):
        assert (result.cubeless_equity, result.cubeful_equity) == pytest.approx(
            (-cube.cubeless_equity, -cube.optimal_equity), abs=3e-6)
    for result in (branch.checker_play(**parent, max_cube_value=cap),
                   batch_checker_play([parent], **options, max_cube_value=cap)[0]):
        move = next(m for m in result.moves if m.board == post['board'])
        anchor = fixed_stake_payout(move.probs, 2, (3, 5), 2)
        assert abs(anchor + cube.cubeless_equity) > 1e-3
        assert (move.cubeless_equity, move.equity) == pytest.approx((anchor, anchor - vig), abs=3e-6)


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


def test_explicit_cube_life_reaches_rollout_cube_decisions():
    import bgbot_cpp as native

    options = dict(weights=WeightConfig.from_model("stage11r"), eval_level="rollout", parallel_threads=1,
                   n_trials=36, truncation_depth=4, truncation_ply=1, decision_ply=1, seed=650083)
    def evaluate(mode):
        engine = BgBotAnalyzer(cube_vig=mode, **options)
        rollout = engine._analyzer._inner._rollout_strategy
        return rollout.cube_decision(CONTACT, 1, native.CubeOwner.CENTERED, cube_x_override=.15)
    assert evaluate("janowski") == evaluate("ridge")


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


def test_default_is_branch_net_for_s11_and_janowski_otherwise():
    s11 = WeightConfig.from_model("stage11r")
    default = BgBotAnalyzer(weights=s11, eval_level="1ply")
    assert default.cube_vig == "branch_net"
    explicit = BgBotAnalyzer(weights=s11, eval_level="1ply", cube_vig="branch_net")
    a = default.cube_action(CONTACT, cube_value=1, cube_owner="centered")
    b = explicit.cube_action(CONTACT, cube_value=1, cube_owner="centered")
    assert (a.equity_nd, a.equity_dt) == (b.equity_nd, b.equity_dt)
    batch = batch_cube_action([dict(board=CONTACT)], weights=s11)[0]
    assert (batch.equity_nd, batch.equity_dt) == pytest.approx((b.equity_nd, b.equity_dt), abs=2e-6)
    assert BgBotAnalyzer(weights=WeightConfig.from_model("stage10"), eval_level="1ply").cube_vig == "janowski"


@pytest.mark.parametrize("option", ["ridge", "branch_net"])
def test_fitted_models_require_s11(option):
    with pytest.raises(ValueError, match="S11"):
        BgBotAnalyzer(weights=WeightConfig.from_model("stage10"), cube_vig=option)


@pytest.mark.parametrize("option,branches", [
    ("janowski", (0.56804341, 0.52583265)),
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


@pytest.mark.parametrize("level,janowski_branches", [
    ("truncated1", (0.55662084, 0.46691114)),
    ("truncated2", (0.53482032, 0.42631704)),
    ("truncated3", (0.56887084, 0.47006845)),
])
def test_named_rollout_uses_its_starting_checker_and_cube_depths(level, janowski_branches):
    options = dict(weights=WeightConfig.from_model("stage11r"), eval_level=level,
                   parallel_threads=1, seed=650083)
    janowski = BgBotAnalyzer(cube_vig="janowski", **options).cube_action(CONTACT)
    branch = BgBotAnalyzer(cube_vig="branch_net", **options).cube_action(CONTACT)
    assert (janowski.equity_nd, janowski.equity_dt) == pytest.approx(janowski_branches, abs=2e-5)
    if level == "truncated1":
        assert (branch.equity_nd, branch.equity_dt) == pytest.approx((0.58074731, 0.51104134), abs=2e-5)
    else:
        # Includes probabilities, standard errors, individual branches and recommendation.
        assert branch == janowski


@pytest.mark.parametrize("checker,cube,branch_equities", [
    (1, 2, (0.57392800, 0.51357090)),
    (2, 1, (0.57776898, 0.51777953)),
])
def test_custom_rollout_with_either_starting_evaluator_at_one_ply(checker, cube, branch_equities):
    options = dict(weights=WeightConfig.from_model("stage11r"), eval_level="rollout",
                   n_trials=36, truncation_depth=3, truncation_ply=1, decision_ply=2,
                   checker=TrialEvalConfig(ply=checker), cube=TrialEvalConfig(ply=cube),
                   parallel_threads=1, seed=650083)
    branch = BgBotAnalyzer(cube_vig="branch_net", **options).cube_action(CONTACT)
    janowski = BgBotAnalyzer(cube_vig="janowski", **options).cube_action(CONTACT)
    assert (branch.equity_nd, branch.equity_dt) == pytest.approx(branch_equities, abs=2e-5)
    assert abs(branch.equity_nd - janowski.equity_nd) > 0.01


def test_custom_deep_rollout_keeps_janowski_at_late_one_ply_and_in_checker_analysis():
    options = dict(weights=WeightConfig.from_model("stage11r"), eval_level="rollout",
                   n_trials=36, truncation_depth=3, truncation_ply=1, decision_ply=1,
                   checker=TrialEvalConfig(ply=2), cube=TrialEvalConfig(ply=2), late_threshold=1,
                   checker_late=TrialEvalConfig(ply=1), cube_late=TrialEvalConfig(ply=1),
                   parallel_threads=1, seed=650083)
    requested = BgBotAnalyzer(cube_vig="branch_net", **options)
    janowski = BgBotAnalyzer(cube_vig="janowski", **options)
    assert requested.cube_action(CONTACT) == janowski.cube_action(CONTACT)
    match = dict(away1=2, away2=4)
    assert requested.post_move_analytics(NEXT_ROLLER, **match) == janowski.post_move_analytics(
        NEXT_ROLLER, **match)
    assert requested.checker_play(PARENT_CHANGED_ROUTE, 3, 1, **match) == janowski.checker_play(
        PARENT_CHANGED_ROUTE, 3, 1, **match)


def test_two_t_checker_screen_uses_the_rollout_model():
    # On this held-out 4-6, the 1P screen admits different moves under the two estimators.
    board = [0, 0, 0, 0, 0, 0, 5, -2, 3, 0, 0, 1, -3, 4, 0, 0, 0, -3, -2, -5, 0, 1, 0, 0, 1, 0]
    options = dict(weights=WeightConfig.from_model("stage11r"), eval_level="truncated2",
                   parallel_threads=1, seed=650083)
    play = dict(board=board, die1=4, die2=6, away1=2, away2=4)
    requested = BgBotAnalyzer(cube_vig="branch_net", **options).checker_play(**play)
    janowski = BgBotAnalyzer(cube_vig="janowski", **options).checker_play(**play)
    assert len(janowski.moves) > 1
    assert requested == janowski
