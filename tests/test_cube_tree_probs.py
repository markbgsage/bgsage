# SPDX-License-Identifier: MPL-2.0
# Copyright (C) 2026 Mark Higgins
"""N-ply cube probabilities come from the cube decision's own search.

The search picks every move by cubeful equity at the analysed cube and score,
so the five probabilities it reports follow the same plays as its equities:
they depend on the match score, and a details call reports exactly what a
plain call does. Exact bearoff positions keep the database's values.
"""

from concurrent.futures import ThreadPoolExecutor

import pytest

import bgbot_cpp
from bgsage import BgBotAnalyzer, flip_board
from bgsage.weights import bearoff_db_path


# At 1-away/4-away with the cube on 2 the search plays differently from the
# unlimited game, and its gammon wins move with it.
MATCH = [1, 2, -1, 3, 3, 2, 3, -1, 2, 0, 0, 0, -3,
         0, 0, 0, 0, -3, 0, -4, 0, -2, 0, 0, 0, 0]
SCORE = dict(cube_value=2, cube_owner="player", away1=1, away2=4)
# A snake (the snake net pins the whole tree) with large doubles pools.
SNAKE = flip_board([0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    1, 0, 1, 0, 2, 3, 3, 2, 2, 1, -7, -7, 0])
# Both sides bearing off: an exact database position.
BEAROFF = [0, 1, 0, 0, 3, 2, 2, 0, 0, 0, 0, 0, 0,
           0, 0, 0, 0, 0, 0, -4, -1, 0, 0, -2, -1, 0]


@pytest.mark.parametrize("level", ["2ply", "3ply", "4ply"])
@pytest.mark.parametrize(("board", "options"), [(MATCH, SCORE), (SNAKE, {})])
def test_details_call_reports_what_the_plain_call_does(board, options, level):
    analyzer = BgBotAnalyzer(eval_level=level, parallel_threads=2)
    plain = analyzer.cube_action(board, **options)
    detailed = analyzer.cube_action(board, incl_2ply_details=True, **options)
    assert detailed.details is not None
    assert detailed.probs == plain.probs
    assert detailed.cubeless_equity == plain.cubeless_equity
    assert (detailed.equity_nd, detailed.equity_dt, detailed.optimal_action) == \
        (plain.equity_nd, plain.equity_dt, plain.optimal_action)


@pytest.mark.parametrize("level", ["3ply", "4ply"])
def test_probabilities_follow_the_match_score(level):
    analyzer = BgBotAnalyzer(eval_level=level, parallel_threads=2)
    unlimited = analyzer.cube_action(MATCH, cube_value=2, cube_owner="player")
    match = analyzer.cube_action(MATCH, **SCORE)
    assert match.probs != unlimited.probs


@pytest.mark.parametrize("details", [False, True])
@pytest.mark.parametrize("level", ["2ply", "3ply", "4ply"])
def test_bearoff_position_reports_database_probabilities(level, details):
    db = bgbot_cpp.BearoffDB()
    assert db.load(bearoff_db_path())
    exact = db.lookup_probs(BEAROFF, post_move=False)
    analyzer = BgBotAnalyzer(eval_level=level, bearoff_db=True)
    cube = analyzer.cube_action(BEAROFF, cube_value=1, cube_owner="centered",
                                incl_2ply_details=details)
    assert cube.probs.to_list() == list(exact)


def test_concurrent_cube_calls_match_serial_calls():
    analyzer = BgBotAnalyzer(eval_level="3ply", parallel_threads=2)
    requests = [(MATCH, SCORE), (SNAKE, {}), (MATCH, {}), (SNAKE, SCORE)]

    def evaluate(request):
        board, options = request
        return analyzer.cube_action(board, **options)

    expected = [evaluate(request) for request in requests]
    with ThreadPoolExecutor(max_workers=2) as pool:
        assert list(pool.map(evaluate, requests * 2)) == expected * 2
