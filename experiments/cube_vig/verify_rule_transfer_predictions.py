"""Replay a fixed panel of the one-roll branches via the public S11 Python API."""
import json

from rule_transfer_predictions import FROZEN, OUT, SETTINGS, _settlement, native, read
from features import BgBotAnalyzer
from bgsage.weights import WeightConfig


def verify():
    engine = BgBotAnalyzer(weights=WeightConfig.from_model("stage11r"), eval_level="1ply",
                           cubeful=True)
    rows = read(FROZEN/"test/draw.jsonl")
    keys = [(tuple(r["board"]), r["cube_value"], r["owner"]) for r in rows]
    with (OUT/"test.raw").open() as stream:
        values = dict(zip(dict.fromkeys(keys), (list(map(float,l.split())) for l in stream), strict=True))
    flip = {"opponent":"player", "player":"opponent", "centered":"centered"}
    ids = [0, 4, 5, 17, 21, 86, 123, 583, 1012, 2012, 3443, 3998]
    cases, static_gap, lookahead_gap = 0, 0., 0.
    for index in ids:
        row = rows[index]
        board, stake, owner = row["board"], row["cube_value"], row["owner"]
        for k, (_, a1, a2) in enumerate(SETTINGS):
            rules = dict(away1=a1, away2=a2, jacoby=k == 0, beaver=k == 0)
            for b, (value, who) in enumerate(((stake,owner), (2*stake,"opponent"))):
                now = engine.cube_action(board, value, who, **rules).equity_nd
                mean = 0.
                for d1 in range(1,7):
                    for d2 in range(1,d1+1):
                        moves = engine.checker_play(board, d1, d2, cube_value=value, cube_owner=who,
                                                    **rules).moves
                        chosen = board
                        if moves:
                            peak = max(m.equity for m in moves)
                            ties = (m for m in moves if m.equity >= peak-1e-6)
                            chosen = min(ties, key=lambda m:(-native.cubeless_equity(m.probs.to_list()),
                                                              m.board)).board
                        award = native.check_game_over(chosen)
                        if award:
                            score = _settlement(1 if who == "centered" and k == 0 else award,
                                                value, a1, a2, False)
                        else:
                            reply = engine.cube_action(native.flip_board(chosen), value, flip[who],
                                                       away1=a2, away2=a1, jacoby=k == 0, beaver=k == 0)
                            score = -reply.optimal_equity
                        mean += (1 if d1 == d2 else 2) * score / 36
                static_gap = max(static_gap, abs(now-values[keys[index]][5+2*k+b]))
                lookahead_gap = max(lookahead_gap, abs(mean-values[keys[index]][15+2*k+b]))
                cases += 1
    report = dict(source_positions=[rows[i]["id"] for i in ids], branches=cases, weighted_rolls=21*cases,
                  static_max_error=static_gap, lookahead_max_error=lookahead_gap)
    if max(static_gap,lookahead_gap) > 2e-6:
        raise ValueError(report)
    print(json.dumps(report, indent=2))
    (OUT/"public_api_audit.json").write_text(json.dumps(report, indent=2)+"\n", encoding="utf-8")


if __name__ == "__main__":
    verify()
