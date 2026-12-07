"""Check feature rows against public 1P cube and checker paths, including match units."""

import numpy as np

from features import build_features, native, PRODUCTION_MODEL
from bgsage import BgBotAnalyzer, STARTING_BOARD


def run():
    analyzer = BgBotAnalyzer(eval_level="1ply", cubeful=True)
    rows, refs = [], []
    roots = [STARTING_BOARD,
             [0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -2, -2, 0, 0, 0, 0, 0, 0]]
    # One of the high-contact structures that an obsolete binary routes to
    # the massive/backgame network instead of the current snake network.
    roots.append([0,0,0,0,0,0,0,-1,0,0,1,0,2,2,2,2,3,2,1,0,0,0,0,-5,-9,0])
    roots.extend(native.possible_moves(STARTING_BOARD, 6, 1)[:3])
    for board in roots:
        for name, cv, a1, a2, craw, jac in [
            ("centered", 1, 0, 0, False, True), ("centered", 1, 0, 0, False, False),
            ("opponent", 2, 0, 0, False, True), ("player", 2, 0, 0, False, True),
            ("player", 2, 3, 2, False, False), ("opponent", 2, 3, 2, False, False),
            ("centered", 1, 1, 2, True, False)]:
            rules = dict(cube_value=cv, cube_owner=name, away1=a1, away2=a2, is_crawford=craw, jacoby=jac)
            rule_row = dict(cube_value=cv, owner=name, away1=a1, away2=a2, is_crawford=craw, jacoby=jac)
            cube = analyzer.cube_action(board, beaver=False, **rules)
            rows.append(dict(id=str(len(rows)), board=board, perspective="pre_roll", **rule_row))
            refs.append(cube.equity_nd)
            if name != "opponent" and not craw:
                rows.append(dict(id=str(len(rows)), board=board, perspective="pre_roll",
                                 **{**rule_row, "cube_value": cv*2, "owner":"opponent"}))
                dt = cube.equity_dt/2
                if a1:
                    mwc = native.eq2mwc(cube.equity_dt, a1, a2, cv, craw)
                    dt = native.mwc2eq(mwc, a1, a2, cv*2, craw)
                refs.append(dt)
            for move in analyzer.checker_play(board, 6, 1, **rules).moves[:2]:
                rows.append(dict(id=str(len(rows)), board=move.board, parent_board=board,
                                 perspective="post_move", **rule_row))
                refs.append(move.equity)
    arrays = build_features(rows)
    worst = np.max(abs(arrays["baseline"] - refs))
    assert worst < 2e-6, worst
    for lo,hi in zip(arrays["hard_lower"],arrays["hard_upper"]):
        assert lo <= hi
    craw = np.array([r["is_crawford"] for r in rows])
    assert np.allclose(arrays["hard_lower"][craw], arrays["hard_upper"][craw])
    centered = np.array([r["owner"]=="centered" and r["jacoby"] for r in rows])
    assert np.all(arrays["absolute_lower"][centered]>=-1) and np.all(arrays["absolute_upper"][centered]<=1)
    print(f"{PRODUCTION_MODEL}: {len(rows)} public API comparisons, max |delta|={worst:.3g}")


if __name__ == "__main__":
    run()

