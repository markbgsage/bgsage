"""Predict unlimited-game vig in the supplied player's perspective using the fitted model."""
import argparse
import json
import os
from pathlib import Path
import pickle

import numpy as np
from threadpoolctl import threadpool_limits

os.environ.setdefault("BGSAGE_BUILD_DIR",str(Path(__file__).resolve().parents[2]/"build"))
from benchmark import DEFAULT_RUN, sha
from features import BgBotAnalyzer, _limits, _outcome_limits, native
from bgsage.weights import bearoff_db_path, default_weights
from population_checker_inputs import checker_inputs
from population_exact import forced_settlement
from population_model_inputs import build_inputs, read_rows
from population_models import predict as fitted_prediction
from population_optimal_net import predict as net_prediction
from population_transfer import branch_heads, prediction as transfer_prediction

FLIP_OWNER = {"centered":"centered","player":"opponent","opponent":"player"}


def winner_cf(package, f):
    kind, model = package["kind"], package["model"]
    if kind == "optimal_net":
        return net_prediction(f,model)
    if kind == "transfer":
        heads = branch_heads(f,{package["archive_key"]:model})
        return transfer_prediction(f,heads,package["method"],package["alpha"])["cf"]
    return fitted_prediction(model,f)[2]


def evaluate(rows, package, use_checker_parent=False, settle_certain=False, *, add_to_checker_base=False):
    """Return CL, CF and their difference, in the supplied player's perspective."""
    if use_checker_parent and add_to_checker_base:
        raise ValueError("Choose one checker-parent treatment")
    output = [None]*len(rows)
    groups = {True:[],False:[]}
    for i,r in enumerate(rows):
        if r.get("away1") or r.get("away2") or r.get("is_crawford") or r.get("max_cube_value"):
            raise ValueError("This fit covers ordinary unlimited play with an uncapped cube")
        if not r.get("jacoby",True) or not r.get("beaver",True):
            raise ValueError("This fit was validated with Jacoby and beavers enabled")
        if r.get("opening") or r.get("perspective") not in ("pre_roll","post_move"):
            raise ValueError("Supply an ordinary pre_roll or completed post_move position")
        post = r["perspective"] == "post_move"
        if post and add_to_checker_base and r.get("parent_board") is None:
            raise ValueError("Adding vig to checker equity requires the board before the checker play")
        board,owner,cv = list(r["board"]),r.get("owner",r.get("cube_owner","centered")),r.get("cube_value",1)
        if len(board)!=26 or min(board[0],board[25])<0 or owner not in FLIP_OWNER or (
            type(cv) is not int or cv<1 or cv & (cv-1) or (cv==1)!=(owner=="centered")):
            raise ValueError("Invalid board, cube owner or stake")
        result = native.check_game_over(board)
        row_id = r.get("id",str(i))
        if result:
            cl=float(result)
            cf=float(np.sign(result)) if owner=="centered" else cl
            output[i]=dict(id=row_id,perspective=r["perspective"],cubeless=cl,vig=cf-cl,cubeful=cf)
            continue
        canonical = dict(id=row_id,board=native.flip_board(board) if post else board,
                         owner=FLIP_OWNER[owner] if post else owner,cube_value=cv,perspective="pre_roll",
                         jacoby=True,beaver=True,away1=0,away2=0,is_crawford=False)
        if settle_certain:
            settled=forced_settlement(canonical["board"],canonical["owner"],True)
            if settled is not None:
                sign=-1 if post else 1
                output[i]=dict(id=row_id,perspective=r["perspective"],cubeless=sign*settled["cl"],
                               vig=sign*settled["vig"],cubeful=sign*settled["cf"])
                continue
        parent_routed = post and use_checker_parent
        if parent_routed:
            if r.get("parent_board") is None:
                raise ValueError("Checker-network mode requires the board before the checker play")
            canonical["predecessor"] = {"parent_board":r["parent_board"]}
        groups[parent_routed].append((i,-1 if post else 1,canonical))
    checker_strategy = None
    for parent_routed,group in groups.items():
        if not group:
            continue
        records = [r for _,_,r in group]
        f = build_inputs(records,verify_public=False)
        if parent_routed:
            checker_inputs(records,f)
        cf = winner_cf(package,f)
        for j,(i,sign,r) in enumerate(group):
            cl = float(sign*f["cl"][j])
            value = float(sign*cf[j])
            if add_to_checker_base and sign == -1:
                # The fit saw roller inputs. Only the cubeless anchor comes from
                # the parent's selected checker network, as in public checker_play.
                vig = value - cl
                if checker_strategy is None:
                    checker_strategy = BgBotAnalyzer(eval_level="1ply",cubeful=False)._analyzer._strategy_1ply
                board = rows[i]["board"]
                cl = float(checker_strategy.evaluate_board(board,rows[i]["parent_board"])["equity"])
                owner = FLIP_OWNER[r["owner"]]
                _,_,lo,hi,*_ = _limits(_outcome_limits(board),0,r["cube_value"],owner,
                                       0,0,False,owner=="centered",cl)
                value = float(np.clip(cl+vig,lo,hi))
            output[i]=dict(id=r["id"],perspective=rows[i]["perspective"],cubeless=cl,vig=value-cl,cubeful=value)
    return output


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("positions",type=Path,help="JSONL with board, perspective, owner and cube_value")
    parser.add_argument("--model",type=Path,default=DEFAULT_RUN.parent/"cube_vig_population_preroll"/"selection"/"direct_branch.pkl")
    checker=parser.add_mutually_exclusive_group()
    checker.add_argument("--checker-parent",action="store_true",help="Use the original parent-selected probabilities throughout the model for post_move rows")
    checker.add_argument("--add-to-checker-base",action="store_true",help="Add the canonical roller's signed vig to the original parent-selected checker cubeless equity, within checker bounds")
    parser.add_argument("--strict-replay",action="store_true",help="Also require the exact experiment binary")
    parser.add_argument("--settle-certain",action=argparse.BooleanOptionalAction,default=True,
                        help="Use exact CL and CF when every next roll settles at the same award (default)")
    args=parser.parse_args()
    with args.model.open("rb") as stream:
        fit=pickle.load(stream)
    assets=set(default_weights().weight_paths_list) | {bearoff_db_path()}
    if {Path(p).name:sha(Path(p)) for p in assets} != fit["asset_sha256"]:
        raise ValueError("1P probability model or bearoff assets differ from the fitted inputs")
    if args.strict_replay and fit["native_sha256"] != sha(Path(native.__file__)):
        raise ValueError("Point BGSAGE_BUILD_DIR at the native evaluator recorded in the model package")
    with threadpool_limits(1):
        for row in evaluate(read_rows(args.positions),fit,args.checker_parent,args.settle_certain,
                            add_to_checker_base=args.add_to_checker_base):
            print(json.dumps(row,allow_nan=False))
