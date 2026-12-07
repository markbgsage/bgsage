"""Verify the S11 branch network against all refreshed test forecasts.

Restore the published experiment files, then run with 'verify' on the current
build. The 'anchors' action regenerates the archived independent checker values
and requires the historical pre-port native build.
"""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path

import numpy as np

from preroll_population import FLIP_OWNER, flipped, read, sha, write_lines

REPO = Path(__file__).resolve().parents[2]
BOUNDED = REPO/"logs/cube_vig_population_bounded"
RUN = REPO/"logs/cube_vig_population_bounded_refresh"
PARITY = RUN/"native_branch"
PIN_WINNER = "d6f350e6bfc2ffa08820c533cc27a9b7c910c515b047b442395b43032ed70c29"
TOL = 3e-6


def dump(path, value):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def references():
    lock = json.loads((RUN/"models/lock.json").read_bytes())
    if (lock["winner"]!="branch_net" or lock["winner_sha256"]!=PIN_WINNER
            or sha(RUN/"models/winner.pkl")!=PIN_WINNER):
        raise ValueError("Validation-selected model differs from the frozen implementation")
    path = RUN/"models/test_predictions.jsonl"
    draw = RUN/"test/draw.jsonl"
    if sha(path)!=lock["predictions_sha256"]["test"] or sha(draw)!=lock["draw_sha256"]["test"]:
        raise ValueError("Held-out panel or forecasts changed")
    rows, pred = read(draw), read(path)
    if len(rows)!=4000 or [r["id"] for r in rows]!=[r["id"] for r in pred]:
        raise ValueError("Incomplete or reordered held-out panel")
    return lock, rows, pred


def anchors():
    os.environ["BGSAGE_BUILD_DIR"] = str(BOUNDED/"native")
    from features import BgBotAnalyzer, native, _limits, _outcome_limits
    from bgsage import WeightConfig
    lock, rows, expected = references()
    if sha(Path(native.__file__))!=lock["native_sha256"]:
        raise ValueError("Checker anchors must come from the pre-port bounded engine")
    weights = WeightConfig.from_model("stage11r")
    strategy = BgBotAnalyzer(weights=weights,eval_level="1ply",cubeful=False)._analyzer._strategy_1ply
    result = []
    for row, target in zip(rows,expected,strict=True):
        board = flipped(row["board"])
        owner = FLIP_OWNER[row["owner"]]
        prediction = target["models"]["branch_net"]
        if target["exact"]:
            cl,cf = -target["cubeless"],-prediction["cf"]
        else:
            cl = strategy.evaluate_board(board,row["predecessor"]["parent_board"])["equity"]
            _,_,lo,hi,*_ = _limits(_outcome_limits(board),0,row["cube_value"],owner,0,0,
                                    False,owner=="centered",cl)
            cf = min(hi,max(lo,cl-prediction["vig"]))
        result.append(dict(id=row["id"],cl=cl,cf=cf))
    PARITY.mkdir(exist_ok=True)
    write_lines(PARITY/"checker_anchors.jsonl",result)
    dump(PARITY/"anchors.json",dict(native_sha256=sha(Path(native.__file__)),
         checker_anchors_sha256=sha(PARITY/"checker_anchors.jsonl"),
         test_forecasts_sha256=lock["predictions_sha256"]["test"], winner_sha256=PIN_WINNER))


def verify():
    os.environ.setdefault("BGSAGE_BUILD_DIR", str(REPO/"build"))
    from features import BgBotAnalyzer, native
    from bgsage import WeightConfig, batch_checker_play, batch_cube_action, batch_post_move_evaluate
    from bgsage.weights import bearoff_db_path
    lock,draw,forecast = references()
    anchored = json.loads((PARITY/"anchors.json").read_bytes())
    if (anchored["native_sha256"]!=lock["native_sha256"] or anchored["winner_sha256"]!=PIN_WINNER
            or anchored["checker_anchors_sha256"]!=sha(PARITY/"checker_anchors.jsonl")
            or anchored["test_forecasts_sha256"]!=lock["predictions_sha256"]["test"]):
        raise ValueError("Independent checker anchors changed")
    checker = read(PARITY/"checker_anchors.jsonl")
    asset_ref = json.loads((RUN/"test/features/features.json").read_bytes())["assets"]
    weights_header = REPO / "cpp/include/bgbot/cube_vig_branch_weights.h"
    if f'inline constexpr char source_sha256[] = "{PIN_WINNER}";' not in weights_header.read_text(encoding="utf-8"):
        raise ValueError("Native coefficients record a different research winner")
    weights = WeightConfig.from_model("stage11r")
    if {Path(f).name:sha(Path(f)) for f in [*weights.weight_paths_list,bearoff_db_path()]}!=asset_ref:
        raise ValueError("Static S11 checker weights or bearoff database changed")
    engine = BgBotAnalyzer(weights=weights,eval_level="1ply",cube_vig="branch_net")
    batch = dict(weights=weights,cube_vig="branch_net",n_threads=4)
    errors = defaultdict(float)
    over = Counter()
    bad = []
    counts = Counter()
    native_vigs = []
    def measure(field,actual,ref,rid,tol=TOL):
        difference = abs(actual-ref)
        if not np.isfinite(difference):
            raise ValueError(f"Nonfinite {field} at {rid}")
        errors[field] = max(errors[field],float(difference))
        if difference > tol:
            over[field] += 1
            if len(bad)<16: bad.append((rid,field,actual,ref))
    for start in range(0,len(draw),64):
        rows = draw[start:start+64]
        pre = [dict(board=r["board"],cube_value=r["cube_value"],cube_owner=r["owner"]) for r in rows]
        post = [dict(board=flipped(r["board"]),cube_value=r["cube_value"],cube_owner=FLIP_OWNER[r["owner"]])
                for r in rows]
        parents = [p|dict(board=r["predecessor"]["parent_board"],die1=r["predecessor"]["dice"][0],
                          die2=r["predecessor"]["dice"][1]) for p,r in zip(post,rows,strict=True)]
        batch_c = batch_cube_action(pre,**batch)
        batch_p = batch_post_move_evaluate(post,**batch)
        batch_m = batch_checker_play(parents,**batch)
        for j,row in enumerate(rows):
            rid = row["id"]
            pol = forecast[start+j]
            anchor = checker[start+j]
            if rid!=anchor["id"]:
                raise ValueError("Checker endpoint identity differs")
            fit = pol["models"]["branch_net"]
            nd,dt,cf,vig = (fit[k] for k in ("nd","dt","cf","vig"))
            cl = pol["cubeless"]
            dc = engine.cube_action(**pre[j])
            native_vigs.append(dc.optimal_equity-dc.cubeless_equity)
            counts["beaver_response_legal_offer"] += bool(dt<0 and row["can_offer"])
            counts["exact"] += pol["exact"]
            counts["parent_anchor_differs"] += abs(anchor["cl"] + cl) > TOL
            effective = min(dt,2*dt)
            for label,c in (("scalar_cube",dc),("batch_cube",batch_c[j])):
                for k,v,expected in (("cubeless",c.cubeless_equity,cl),("optimal",c.optimal_equity,cf),
                        ("vig",c.optimal_equity-c.cubeless_equity,vig),("no_double",c.equity_nd,nd),
                        ("double_take",c.equity_dt/(2 if c.is_beaver else 1),dt),
                        ("displayed_double_take_or_beaver",c.equity_dt,effective),("double_pass",c.equity_dp,1.)):
                    measure(label+"."+k,v,expected,rid)
                for k,v,expected in (("beaver",c.is_beaver,dt<0),
                        ("double",c.should_double,row["can_offer"] and min(1.,effective)>nd),
                        ("take",c.should_take,not row["can_offer"] or effective<=1.)):
                    measure(label+"."+k,int(v),int(expected),rid,0.)
            p = engine.post_move_analytics(**post[j])
            for label,val in (("scalar_post",p),("batch_post",batch_p[j])):
                for k,actual,ref in (("cubeless",val.cubeless_equity,-cl),("optimal",val.cubeful_equity,-cf),
                                     ("vig",val.cubeful_equity-val.cubeless_equity,-vig)):
                    measure(label+"."+k,actual,ref,rid)
                for ix,(a,b) in enumerate(zip(val.probs.to_list(), native.invert_probs_py(dc.probs.to_list()),strict=True)):
                    measure(label+".prob"+str(ix),a,b,rid)
            m = engine.checker_play(**parents[j])
            batch_result = batch_m[j]
            if len(m.moves)!=len(batch_result.moves):
                raise ValueError(f"Different legal move sets at {rid}")
            counts["candidate_moves"] += len(m.moves)
            for label,result in (("scalar_checker",m),("batch_checker",batch_result)):
                found = next(play for play in result.moves if play.board==post[j]["board"])
                measure(label+".cubeless",found.cubeless_equity,anchor["cl"],rid)
                measure(label+".cubeful",found.equity,anchor["cf"],rid)
                measure(label+".vig",found.equity-found.cubeless_equity,anchor["cf"]-anchor["cl"],rid)
            by_board = {tuple(play.board):play for play in batch_result.moves}
            for play in m.moves:
                other = by_board[tuple(play.board)]
                measure("all_candidates.scalar_batch_cf",play.equity,other.equity,rid)
                measure("all_candidates.scalar_batch_cl",play.cubeless_equity,other.cubeless_equity,rid)
    labels = read(RUN/"test/labels/labels.jsonl")
    if [r["id"] for r in labels] != [r["id"] for r in draw]:
        raise ValueError("Mismatched test references")
    y = np.array([r["target_vig"] for r in labels])
    rmse = float(np.mean((native_vigs-y)**2)**.5)
    score = json.loads((RUN/"scores.json").read_bytes())
    frozen_rmse = score["scopes"]["all"]["scores"]["bounded_refit"]["branch_net"]["vig_rmse"]
    measure("test_vig_rmse",rmse,frozen_rmse,"all")
    report = dict(passed=not bool(over), positions=len(draw), tolerance=TOL, counts=dict(counts),
                  failed_check_counts=dict(over), largest_errors=dict(errors), first_failures=bad,
                  native_test_vig_rmse=rmse, frozen_test_vig_rmse=frozen_rmse, winner_sha256=PIN_WINNER,
                  weights_header_sha256=sha(weights_header), native_sha256=sha(Path(native.__file__)), assets=asset_ref,
                  test_forecast_sha256=lock["predictions_sha256"]["test"], checker_anchor_manifest=anchored)
    dump(PARITY/"public_parity.json",report)
    print(json.dumps({k:v for k,v in report.items() if k!="assets"},indent=2))
    if over:
        raise ValueError("Native branch model differs from the held-out forecast")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["anchors","verify"])
    parser.add_argument("--run", type=Path, default=RUN, help="Restored refreshed run directory")
    args=parser.parse_args()
    RUN = args.run
    PARITY = RUN/"native_branch"
    if args.action=="anchors":
        anchors()
    else:
        verify()
