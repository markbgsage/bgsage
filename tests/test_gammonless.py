"""Stage 13 and 14 gammonless unlimited. Exercise the same analyzer across rules."""
from types import SimpleNamespace

import numpy as np
import pytest

from bgsage import (
    STARTING_BOARD, BgBotAnalyzer, GameConfig, WeightConfig, batch_checker_play, batch_cube_action,
    batch_post_move_evaluate, simulate_game,
)

CONTACT = [0, -1, 0, 0, 3, -2, 3, 3, 2, 0, 2, 0, 0, 0, 0, 0, 2, -1, -1, -2, -2, -3, -2, 0, -1, 0]
FINISH = [0, 1, -1] + [0] * 21 + [-14, 0]


@pytest.fixture(params=['stage13', 'stage14'])
def weights(request):
    return WeightConfig.from_model(request.param)


def singles(out):
    assert sum(out.probs78) == pytest.approx(1, abs=1e-5)
    assert out.gammon_win == out.gammon_loss == 0


@pytest.mark.parametrize('level', ['1ply', '2ply', '3ply', 'truncated1', 'rollout'])
def test_settlement_and_jacoby(level, weights):
    a = BgBotAnalyzer(weights=weights, eval_level=level, n_trials=36, parallel_threads=2)
    kw = dict(cube_value=2, cube_owner='player', gammonless=True)
    move = a.checker_play(FINISH, 2, 1, **kw).moves[0]
    assert move.equity == move.cubeless_equity == 1
    assert move.probs.backgammon_win == 1
    singles(move.outcomes)
    c = a.cube_action(CONTACT, **kw)
    other = a.cube_action(CONTACT, jacoby=False, **kw)
    assert (c.equity_nd, c.equity_dt) == pytest.approx((other.equity_nd, other.equity_dt))
    assert c.cubeless_equity == pytest.approx(2*c.probs.win - 1, abs=2e-6)
    for out in (c.outcomes_nd, c.outcomes_dt, c.outcomes_optimal):
        singles(out)


@pytest.mark.parametrize('level', ['1ply', '2ply'])
def test_mixed_batch_and_cache(level, weights):
    a = BgBotAnalyzer(weights=weights, eval_level=level, parallel_threads=1)
    rows = [dict(board=CONTACT, gammonless=value) for value in
            [False, True, 'janowski', 'zero_price', False, True]]
    cubes = batch_cube_action(rows, weights=weights, eval_level=level, n_threads=2)
    plays = batch_checker_play([dict(r, die1=6, die2=4) for r in rows], weights=weights, eval_level=level, n_threads=2)
    posts = batch_post_move_evaluate(rows, weights=weights, eval_level=level, n_threads=2)
    for row, cube, play, post in zip(rows, cubes, plays, posts):
        c = a.cube_action(**row)
        m = a.checker_play(die1=6, die2=4, **row).moves[0]
        assert (cube.equity_nd, cube.equity_dt) == pytest.approx((c.equity_nd, c.equity_dt), abs=2e-6)
        assert play.moves[0].board == m.board
        assert play.moves[0].equity == pytest.approx(m.equity, abs=2e-6)
        assert post.cubeful_equity == pytest.approx(a.post_move_analytics(**row).cubeful_equity, abs=2e-6)
        if row['gammonless']:
            singles(play.moves[0].outcomes)
            singles(post.outcomes)
            singles(cube.outcomes_dt)
    assert cubes[0].equity_nd != cubes[1].equity_nd


def test_dead_cube_and_live_beavers(weights):
    a = BgBotAnalyzer(weights=weights)
    kw = dict(gammonless=True)
    dmp = a.cube_action(STARTING_BOARD, away1=1, away2=1, is_crawford=True)
    capped = a.cube_action(STARTING_BOARD, max_cube_value=2, **kw)
    assert capped.equity_dt == pytest.approx(2*dmp.equity_nd)
    assert not capped.is_beaver
    on = a.cube_action(STARTING_BOARD, beaver=True, **kw)
    off = a.cube_action(STARTING_BOARD, beaver=False, **kw)
    assert on.is_beaver and not off.is_beaver
    assert on.equity_dt == pytest.approx(2*off.equity_dt)
    assert on.outcomes_dt.cube_probs[:2] == (0, 0)


def test_verified_bearoff_control(weights):
    board = [0] * 26
    board[1], board[6], board[23] = 1, 1, -2
    a = BgBotAnalyzer(weights=weights, eval_level='2ply')
    regular = a.cube_action(board, jacoby=False, beaver=False)
    c = a.cube_action(board, gammonless=True, beaver=False)
    assert not c.should_double
    assert (c.equity_nd, c.equity_dt) == pytest.approx((regular.equity_nd, regular.equity_dt))


def test_record_paths(weights):
    a = BgBotAnalyzer(weights=weights, eval_level='rollout', n_trials=36, parallel_threads=2)
    rec = a.record_paths(CONTACT, gammonless=True)
    assert not rec['jacoby_single'].any()
    assert np.all(rec['multiplier'][rec['end_kind'] == 1] == 1)
    assert np.all(np.abs(rec['raw']) == rec['final_cube'])
    vr = rec['raw'].sum() - rec['luck'][rec['luck_valid']].sum()
    assert vr/36 == pytest.approx(a.cube_action(CONTACT, gammonless=True).equity_nd, abs=2e-6)


def test_beaver_settlement():
    class Policy:
        def cube_action(self, board, **kw):
            assert kw['gammonless'] and not kw['jacoby']
            return SimpleNamespace(should_double=True, should_take=True, is_beaver=True)

        def checker_play(self, board, *dice, **kw):
            assert kw['cube_owner'] == 'opponent'
            return BgBotAnalyzer().checker_play(board, *dice, **kw)

    game = simulate_game(config=GameConfig(start_board=tuple(FINISH), first_roll=(2, 1),
                                          gammonless=True, beaver=True), players=(Policy(), Policy()))
    assert game['points'] == 4 and game['win_type'] == 'single'
    assert game['turns'][0]['cube_action'] == 'double/beaver'


def test_no_match_or_implicit_legacy_fallback(weights):
    with pytest.raises(ValueError, match='unlimited'):
        BgBotAnalyzer(weights=weights).cube_action(STARTING_BOARD, away1=1, away2=1, gammonless=True)
    with pytest.raises(ValueError, match='Stage 13'):
        BgBotAnalyzer(weights=WeightConfig.from_model('stage12')).checker_play(
            STARTING_BOARD, 6, 4, gammonless=True)
    with pytest.raises(ValueError, match='unlimited'):
        GameConfig(match_length=3, gammonless=True)


@pytest.mark.parametrize('model', ['stage13', 'stage14'])
def test_head_to_head_scoring_and_luck(model):
    from bgsage.h2h import run_head_to_head
    r = run_head_to_head(games=4, workers=1, seed=96, gammonless=True, beaver=True,
                         model_b=model, reference_model=model)
    assert r['rules']['gammonless'] and r['rules']['beaver'] and not r['rules']['jacoby']
    for g in r['games']:
        assert abs(g['raw_points']) == g['cube_at_end']
        assert g['win_type'] == 'single' and np.isfinite(g['luck_points'])


def test_head_to_head_per_seat_decision_override():
    from bgsage import h2h

    class Recorder:
        def __init__(self):
            self.calls = []

        def checker_play(self, board, d1, d2, **kw):
            self.calls.append(kw)

        def choose_move(self, board, d1, d2, **kw):
            self.calls.append(kw)

        def cube_action(self, board, **kw):
            self.calls.append(kw)

    rec = Recorder()
    h2h._GammonlessDecisions(rec, False).cube_action(STARTING_BOARD, jacoby=False, gammonless=True)
    h2h._GammonlessDecisions(rec, True).checker_play(STARTING_BOARD, 3, 1, jacoby=True)
    assert rec.calls == [{'jacoby': False}, {'jacoby': True, 'gammonless': True}]
    h2h._GammonlessDecisions(rec, False).choose_move(STARTING_BOARD, 3, 1, gammonless=True)
    h2h._GammonlessDecisions(rec, True).choose_move(STARTING_BOARD, 3, 1, gammonless=False)
    assert rec.calls[2:] == [{}, {'gammonless': True}]

    r = h2h.run_head_to_head(games=2, workers=1, seed=7, gammonless=True, gammonless_b=False)
    assert r['rules']['gammonless'] and 'decides_gammonless' not in r['player_a']
    assert r['player_b']['decides_gammonless'] is False
    for g in r['games']:
        assert abs(g['raw_points']) == g['cube_at_end'] and g['win_type'] == 'single'
    r = h2h.run_head_to_head(games=2, workers=1, seed=7, model_a='stage14', gammonless_a=True)
    assert r['player_a']['decides_gammonless'] is True and not r['rules'].get('gammonless')
    with pytest.raises(ValueError, match='Sage seat'):
        h2h.run_head_to_head(games=2, gammonless=True, gammonless_b=False, bot_b='gnubg')
    with pytest.raises(ValueError, match='Stage 13'):
        h2h.run_head_to_head(games=2, gammonless_a=True, model_a='stage12')


@pytest.mark.parametrize('level', ['2ply', '3ply'])
def test_capped_beaver_details(level, weights):
    a = BgBotAnalyzer(weights=weights, eval_level=level, parallel_threads=2)
    board = [0] * 26
    board[6], board[24] = 15, -15
    c = a.cube_action(board, gammonless=True, beaver=True, max_cube_value=4, incl_2ply_details=True)
    assert c.is_beaver
    fixed = a.cube_action(board, gammonless=True, cube_value=4, cube_owner='opponent', max_cube_value=4)
    assert c.equity_dt == pytest.approx(4 * fixed.equity_nd)
    for branch in ('nd', 'dt'):
        rows = c.details[branch]
        assert len(rows) == 21
        avg = sum(r['cubeful_equity'] * (1 if r['die1'] == r['die2'] else 2) for r in rows) / 36
        assert avg == pytest.approx(getattr(c, 'equity_' + branch), abs=2e-6)


@pytest.mark.parametrize('level', ['1ply', '2ply', '3ply', 'truncated1', 'rollout'])
def test_capped_choice_is_cheaper_response(level, weights):
    a = BgBotAnalyzer(weights=weights, eval_level=level, n_trials=36, parallel_threads=2)
    board = [0, 0, 0, 0, 0, -2, 5, 0, 5, 0, 0, 0, -3, 3, 0, 0, -2, -2, 0, -4, -2, 0, 1, 0, 1, 0]
    kw = dict(gammonless=True, max_cube_value=4)
    c = a.cube_action(board, beaver=True, **kw)
    take = a.cube_action(board, beaver=False, **kw).equity_dt
    beaver = 4 * a.cube_action(board, cube_value=4, cube_owner='opponent', **kw).equity_nd
    assert c.equity_dt == pytest.approx(min(take, beaver), abs=2e-6)
