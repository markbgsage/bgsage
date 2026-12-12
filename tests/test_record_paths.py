# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""Recorded rollouts: RolloutStrategy.record_paths / BgBotAnalyzer.record_paths.

The recorder shares its trial driver with cube_decision, so these tests check
both halves: with recording off every rollout reproduces its fixed-seed
result, and with recording on each
recorded game is legal, self-consistent and agrees with cube_decision.

Small trial counts keep the suite to a few minutes:

    python -m pytest tests/test_record_paths.py -s
"""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from . import record_paths_regression_cases as cases  # sets up the import paths

import bgbot_cpp  # noqa: E402
from bgsage import STARTING_BOARD, BgBotAnalyzer, TrialEvalConfig, WeightConfig  # noqa: E402

SEED = 4242
OPENING = list(STARTING_BOARD)
# Both sides closed out with three on the bar: nobody can ever move, so every
# game runs to the 200-half-move cap.
DANCE = [3, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
         -2, -2, -2, -2, -2, -2, 3]
# The starting player on the bar against a 5-point board: only a 1 enters, so
# 25 of the 36 opening rolls dance and move 0 has a single legal "play".
BAR_DANCE = [0] * 26
BAR_DANCE[25], BAR_DANCE[24], BAR_DANCE[6], BAR_DANCE[8], BAR_DANCE[13] = 1, 1, 5, 3, 5
BAR_DANCE[12] = -5
for _p in (19, 20, 21, 22, 23):
    BAR_DANCE[_p] = -2

_ANALYZERS: dict = {}
_RECORDS: dict = {}


def analyzer(ply, cube_ply=None, n_trials=144, threads=8, db=True, cube_vig=None):
    key = (ply, cube_ply or ply, n_trials, threads, db, cube_vig)
    if key not in _ANALYZERS:
        _ANALYZERS[key] = BgBotAnalyzer(
            weights=WeightConfig.from_model("stage12"),
            eval_level="rollout", n_trials=n_trials, truncation_depth=0, decision_ply=1,
            checker=TrialEvalConfig(ply=ply), cube=TrialEvalConfig(ply=cube_ply or ply),
            ultra_late_threshold=9999, seed=SEED, parallel_threads=threads, bearoff_db=db,
            cube_vig=cube_vig)
    return _ANALYZERS[key]


def record(name, board, ply, cube_ply=None, n_trials=144, threads=8, db=True,
           cube_vig=None, **kw):
    key = (name, ply, cube_ply, n_trials, threads, db, cube_vig, tuple(sorted(kw.items())))
    if key not in _RECORDS:
        a = analyzer(ply, cube_ply, n_trials, threads, db, cube_vig)
        a.set_seed(SEED)
        _RECORDS[key] = a.record_paths(board, **kw)
    return _RECORDS[key]


def steps_of(d, t):
    o = int(d["step_offset"][t])
    return range(o, o + int(d["n_steps"][t]))


def vr_values(d):
    """Each trial's variance-reduced value, summed in the engine's own order."""
    out = []
    for t in range(d["n_trials"]):
        s = list(steps_of(d, t))
        luck = 0.0
        for j in s[1:]:
            luck += float(d["luck"][j])
        out.append(float(d["raw"][t]) - luck)
    return out


# A spread of cases: money/match, centred/doubled cube, 1-ply and N-ply play.
RECORDED = [
    ("opening_1p", OPENING, 1, {}),
    ("contact_2p", cases.CONTACT, 2, {}),
    ("match_1p", cases.PRIMING, 1, dict(away1=5, away2=3)),
    ("dt_branch_1p", cases.CONTACT, 1,
     dict(cube_value=2, cube_owner="opponent", basis_cube_value=1)),
    ("race_2p", cases.RACE, 2, {}),
    ("direct_contact_2p", cases.CONTACT, 2, {}),
    ("direct_match_1p", cases.PRIMING, 1, dict(away1=5, away2=3)),
    ("direct_dt_1p", cases.CONTACT, 1, dict(cube_value=2, cube_owner="opponent", basis_cube_value=1)),
]


@pytest.fixture(scope="module", params=RECORDED, ids=[r[0] for r in RECORDED])
def rec(request):
    name, board, ply, kw = request.param
    if name.startswith("direct_"):
        az = BgBotAnalyzer(weights=WeightConfig.from_model("stage13"), eval_level="rollout",
                           n_trials=72, decision_ply=ply, parallel_threads=4, seed=SEED)
        return board, ply, az.record_paths(board, **kw)
    return board, ply, record(name, board, ply, **kw)


# ---------------------------------------------------------------- regression

def test_recording_off_is_byte_identical_to_fixtures():
    expected = json.loads(cases.FIXTURE.read_text(encoding="utf-8"))["cases"]
    got = cases.compute_all()
    bad = [n for n in expected if json.loads(json.dumps(got[n])) != expected[n]]
    assert not bad, f"rollouts changed with recording off: {bad}"


# -------------------------------------------------------------- structure

def test_moves_are_legal(rec):
    board, _, d = rec
    for t in range(d["n_trials"]):
        prev = list(board)
        for s in steps_of(d, t):
            after = d["board_after"][s].astype(int).tolist()
            if d["cube_action"][s] == 4:      # a pass: no roll, no play
                assert after == prev
                break
            d1, d2 = (int(x) for x in d["dice"][s])
            assert 1 <= d1 <= 6 and 1 <= d2 <= 6
            legal = [list(b) for b in bgbot_cpp.possible_moves(prev, d1, d2)]
            assert after in legal or (not legal and after == prev), (t, s)
            prev = list(bgbot_cpp.flip_board(after))


def test_first_candidate_is_the_played_move(rec):
    _, ply, d = rec
    plies = set()
    for s in range(len(d["cube_action"])):
        c, n_legal = int(d["cand_count"][s]), int(d["n_legal"][s])
        assert c <= 5 and c <= n_legal
        if d["cube_action"][s] == 4:
            assert c == 0 and n_legal == 0
            continue
        assert c == min(5, n_legal), (s, c, n_legal)
        if c:
            o = int(d["cand_offset"][s])
            assert np.array_equal(d["cand_board"][o], d["board_after"][s])
            plies.update(int(p) for p in d["cand_ply"][o:o + c])
            assert np.all(np.isfinite(d["cand_equity"][o:o + c]))
    assert plies <= {1, ply, 255}
    if ply > 1:
        assert ply in plies          # the N-ply rescore is recorded


def test_step_zero_and_luck_flags(rec):
    _, _, d = rec
    first = d["step_offset"]
    assert not d["luck_valid"][first].any()
    assert np.all(np.isfinite(d["probs_after"][first]))
    assert np.all(np.isfinite(d["value_after"][first]))
    assert np.all(d["cube_action"][first] == 0)          # the root decision is the caller's
    later = np.ones(len(d["luck"]), bool)
    later[first] = False
    passes = d["cube_action"] == 4
    assert np.all(d["luck_valid"][later & ~passes])
    assert not d["luck_valid"][passes].any()
    assert np.all(d["luck"][passes] == 0.0)
    assert np.all(np.isnan(d["value_after"][passes]))


def test_cube_fields_are_consistent(rec):
    _, _, d = rec
    act = d["cube_action"]
    can = d["can_double"]
    assert np.all(can[act > 0])
    assert np.all(act[can] > 0)
    assert np.all(np.isnan(d["cd_values"][~can]))
    assert np.all(np.isfinite(d["cd_values"][can]))
    assert np.all(d["cd_ply"][~can] == 0)
    take = act == 2
    assert np.all(d["cube_value_after"][take] == 2 * d["cube_value_before"][take])
    assert np.all(d["cube_owner_after"][take] == 2)
    beaver = act == 3
    assert np.all(d["cube_value_after"][beaver] == 4 * d["cube_value_before"][beaver])
    same = (act <= 1) | (act == 4)
    assert np.all(d["cube_value_after"][same] == d["cube_value_before"][same])


# ------------------------------------------------------------------ luck


def test_recorded_opening_scores_include_the_next_cube_decision():
    # In this contact position 1-1 frequently leaves an immediate cash.
    # The fixed ND branch belongs to the recorded opening player. After
    # their checker play, the next player is free to double. The reference,
    # cube_decision_1ply, is Janowski only, so the rollout is pinned to it.
    board = [0, 0, 0, 2, -2, 3, 3, 2, 2, 2, -1, 0, 0,
             0, 0, 0, -1, 0, -2, -2, -2, -2, -1, -2, 1, 0]
    d = record("next_player_cash", board, 1, n_trials=36, cube_vig="janowski")
    offers = 0
    for step in d["step_offset"]:
        p, gw, bw, gl, bl = map(float, d["probs_after"][step])
        decision = bgbot_cpp.cube_decision_1ply([1 - p, gl, bl, gw, bw])
        assert d["value_after"][step] == pytest.approx(-decision.optimal_equity, abs=2e-6)
        offers += decision.optimal_equity > decision.equity_nd + 0.01
    assert offers > 0


def test_roll_luck_sums_to_zero_over_each_fan():
    # 1,296 trials: every ordered first roll appears 36 times, followed by every
    # ordered second roll exactly once. Step 1 of the trials sharing a first
    # roll is one position, so its 36 roll lucks are a full fan and sum to zero;
    # the step-0 lucks of all trials sum to zero too (the stratified first roll).
    # Roll luck is Janowski VR luck; under a fitted estimator value_after is
    # that estimator's, so the fan-mean identity below holds only under Janowski.
    d = record("opening_1296", OPENING, 1, n_trials=1296, cube_vig="janowski")
    first = d["step_offset"]
    assert abs(d["luck"][first].sum()) < 1e-9
    assert np.abs(d["luck_cl"][first].sum(axis=0)).max() < 1e-9
    groups: dict = {}
    for t in range(d["n_trials"]):
        s0 = int(first[t])
        if d["n_steps"][t] < 2 or d["cube_action"][s0 + 1] == 4:
            continue
        groups.setdefault(tuple(d["dice"][s0]), []).append(s0 + 1)
    full = [g for g in groups.values() if len(g) == 36]
    assert len(full) >= 30
    for g in full:
        assert abs(d["luck"][g].sum()) < 1e-9
        assert np.abs(d["luck_cl"][g].sum(axis=0)).max() < 1e-9
        # The played reply is the fan's pick, so value_after - luck is the
        # fan's mean: one number for the whole group.
        spread = np.ptp(d["value_after"][g].astype(float) - d["luck"][g])
        assert spread < 1e-6


@pytest.mark.parametrize("cube_ply", [1, 3])
@pytest.mark.parametrize("board", [OPENING, cases.CONTACT, cases.RACE],
                         ids=["opening", "contact", "race"])
def test_matches_cube_decision_nd_at_1ply(board, cube_ply):
    # With 1-ply checker play the recorded game is cube_decision's ND branch,
    # trial for trial, and roll luck is the engine's luck. The binding returns
    # ND as float32, so compare at that precision, exactly. The bearoff DB is
    # off: with it, 1-ply bearoff plays are chosen by the raw net while the VR
    # mean ranks by the DB, so the engine's play luck is not roll luck there.
    a = analyzer(1, cube_ply, db=False)
    a.set_seed(SEED)
    d = a.record_paths(board)
    a.set_seed(SEED)
    nd = a.cube_action(board).equity_nd
    mean = sum(vr_values(d)) / d["n_trials"]
    assert np.float32(mean) == np.float32(nd), (mean, nd)


@pytest.mark.parametrize("ply,db", [(1, True), (2, True)], ids=["1p-db", "2p"])
def test_agrees_with_cube_decision_nd_within_noise(ply, db):
    a = analyzer(ply, db=db)
    a.set_seed(SEED)
    d = a.record_paths(cases.CONTACT)
    a.set_seed(SEED)
    ca = a.cube_action(cases.CONTACT)
    v = np.array(vr_values(d))
    se = v.std(ddof=0) / np.sqrt(len(v))
    combined = np.hypot(se, ca.equity_nd_se)
    assert abs(v.mean() - ca.equity_nd) < 3 * combined, (v.mean(), ca.equity_nd, combined)


def test_roll_luck_has_zero_mean_at_nply():
    d = record("contact_2p", cases.CONTACT, 2)
    ok = d["luck_valid"]
    luck = d["luck"][ok]
    assert abs(luck.mean()) < 4 * luck.std() / np.sqrt(len(luck))


# ---------------------------------------------------------------- threads

@pytest.mark.parametrize("ply", [1, 2])
def test_thread_count_invariance(ply):
    one = record(f"threads_{ply}", cases.CONTACT, ply, n_trials=72, threads=1)
    many = record(f"threads_{ply}", cases.CONTACT, ply, n_trials=72, threads=8)
    assert one.keys() == many.keys()
    for k in one:
        a, b = one[k], many[k]
        if isinstance(a, np.ndarray):
            assert a.dtype == b.dtype and a.shape == b.shape, k
            assert np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), k
        else:
            assert a == b, k


def test_forced_opening_plays_wait_for_the_published_opening_row():
    # Step 0's probabilities and value come from the opening table, which the
    # parallel prefill publishes roll by roll while other workers already run
    # trials. A forced opening play (a dance here, 900 of 1,296 trials) skips
    # the move-0 cache, so it must wait for its roll's row by itself; reading
    # early recorded zeros or a torn value. Oversubscribe the pool to widen
    # that window and hold every trial's step 0 to the serial table, by roll.
    serial = record("bar_dance", BAR_DANCE, 1, n_trials=36, threads=1)
    first = serial["step_offset"]
    table = {}
    for s in first:
        roll = tuple(sorted(int(x) for x in serial["dice"][s]))
        table[roll] = (serial["probs_after"][s], serial["value_after"][s])
    assert len(table) == 21
    a = analyzer(1, n_trials=1296, threads=128)
    for rep in range(5):
        a.set_seed(SEED + rep)
        d = a.record_paths(BAR_DANCE)
        s0 = d["step_offset"]
        assert int((d["n_legal"][s0] == 1).sum()) == 900
        for t, s in enumerate(s0):
            roll = tuple(sorted(int(x) for x in d["dice"][s]))
            probs, value = table[roll]
            assert np.array_equal(d["probs_after"][s], probs), (rep, t, roll)
            assert d["value_after"][s] == value, (rep, t, roll)


def _in_bearoff_range(board):
    """The bearoff database's range, for a mover-view post-move board."""
    return (board[0] == 0 and board[25] == 0
            and all(v >= 0 for v in board[1:19]) and all(v <= 0 for v in board[7:25]))


def test_played_candidate_agrees_with_probs_after_at_1ply_with_the_bearoff_db():
    # At 1P the candidates are scored by the evaluator probs_after uses, exact
    # for in-range boards. That includes an all-bearoff roll, which the raw
    # net picks: its pick stays first, but scored by the database it is the
    # same board, so the same probabilities.
    d = record("race_1p", cases.RACE, 1)
    has = d["cand_count"] > 0
    o = d["cand_offset"][has]
    diff = np.abs(d["cand_probs"][o].astype(float) - d["probs_after"][has]).max(axis=1)
    assert diff.max() < 1e-5, diff.max()
    played = d["board_after"][has].astype(int)
    in_range = np.array([_in_bearoff_range(b) for b in played])
    assert in_range.sum() > 500                      # the race is mostly bear-off
    assert np.all(d["cand_ply"][o][in_range] == 255)
    over = np.array([bgbot_cpp.check_game_over(b.tolist()) != 0 for b in played])
    assert np.all(d["cand_ply"][o][~in_range & ~over] == 1)


# ---------------------------------------------------------------- endings

def test_bearoff_and_pass_endings():
    d = record("contact_1p", cases.CONTACT, 1)
    ek = d["end_kind"]
    assert (ek == 1).any() and (ek == 2).any()
    for t in range(d["n_trials"]):
        last = steps_of(d, t)[-1]
        n = int(d["n_steps"][t])
        mover_is_sp = (n - 1) % 2 == 0
        if ek[t] == 1:
            result = bgbot_cpp.check_game_over(d["board_after"][last].astype(int).tolist())
            assert result > 0
            assert d["winner"][t] == (1 if mover_is_sp else -1)
            assert d["multiplier"][t] == result
            assert d["offered_cube"][t] == 0
            assert np.all(np.abs(d["cl_cont_luck"][t]) == 0)
            assert set(np.unique(d["cl_raw"][t])) <= {0.0, 1.0}
            assert abs(d["raw"][t]) == d["final_cube"][t] * (
                1 if d["jacoby_single"][t] else int(d["multiplier"][t]))
        elif ek[t] == 2:
            assert d["cube_action"][last] == 4
            assert tuple(d["dice"][last]) == (0, 0)
            assert d["winner"][t] == (1 if mover_is_sp else -1)   # the doubler
            assert d["multiplier"][t] == 1
            assert d["final_cube"][t] == d["cube_value_before"][last]
            assert d["offered_cube"][t] == 2 * d["cube_value_before"][last]
            assert abs(d["raw"][t]) == d["final_cube"][t]
    # After a pass the board plays on for cubeless accounting only: its roll
    # luck lands in cl_cont_luck, and most continuations finish the game.
    passed = ek == 2
    assert np.abs(d["cl_cont_luck"][passed]).sum(axis=1).min() > 0
    finished = [set(np.unique(r)) <= {0.0, 1.0} for r in d["cl_raw"][passed]]
    assert np.mean(finished) > 0.5


def test_move_cap():
    d = record("dance", DANCE, 1, n_trials=36)
    assert np.all(d["end_kind"] == 3)
    assert np.all(d["n_steps"] == 200)
    assert np.all(d["winner"] == 0) and np.all(d["multiplier"] == 0)
    # A dance is one legal "play": the unchanged board.
    assert np.all(d["n_legal"] == 1) and np.all(d["cand_count"] == 1)
    assert np.array_equal(d["cand_board"], d["board_after"])
    flipped = np.array([bgbot_cpp.flip_board(b.astype(int).tolist()) for b in d["board_after"]])
    assert np.array_equal(d["board_after"][1:200], flipped[0:199])
    assert np.all(np.isfinite(d["raw"]))


def test_match_values_are_mwc():
    d = record("match_1p", cases.PRIMING, 1, away1=5, away2=3)
    assert np.all((d["raw"] >= 0) & (d["raw"] <= 1))
    played = d["cube_action"] != 4
    va = d["value_after"][played]
    assert np.all((va >= -1e-6) & (va <= 1 + 1e-6))
    cd = d["cd_values"][d["can_double"]]
    assert np.all((cd >= -1e-5) & (cd <= 1 + 1e-5))
    assert np.all((d["cand_equity"] >= -1e-5) & (d["cand_equity"] <= 1 + 1e-5))


def test_preconditions_are_enforced():
    truncated = BgBotAnalyzer(weights=WeightConfig.from_model("stage12"), eval_level="truncated1", parallel_threads=2)
    with pytest.raises(ValueError):
        truncated.record_paths(OPENING)
    odd = BgBotAnalyzer(weights=WeightConfig.from_model("stage12"), eval_level="rollout", n_trials=40, truncation_depth=0,
                        checker=TrialEvalConfig(ply=1), cube=TrialEvalConfig(ply=1),
                        ultra_late_threshold=9999, parallel_threads=2)
    with pytest.raises(ValueError):
        odd.record_paths(OPENING)
    drop = BgBotAnalyzer(weights=WeightConfig.from_model("stage12"), eval_level="rollout", n_trials=36, truncation_depth=0,
                         checker=TrialEvalConfig(ply=1), cube=TrialEvalConfig(ply=1),
                         ultra_late_threshold=2, parallel_threads=2)
    with pytest.raises(ValueError):
        drop.record_paths(OPENING)


# ---------------------------------------------------------------- overhead

def test_overhead_is_reported():
    a = analyzer(1, n_trials=1296)
    a.set_seed(SEED)
    t0 = time.perf_counter()
    a.cube_action(cases.CONTACT)
    t1 = time.perf_counter()
    a.set_seed(SEED)
    d = a.record_paths(cases.CONTACT)
    t2 = time.perf_counter()
    off, on = t1 - t0, t2 - t1
    print(f"\n1,296 trials, 1P/1P: cube_action {off:.2f}s, record_paths {on:.2f}s "
          f"({len(d['luck'])} steps, {len(d['cand_ply'])} candidates)")
    assert on < 4 * off + 1.0
