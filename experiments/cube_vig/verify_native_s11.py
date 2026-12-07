"""Replay the deployed S11 option against the three frozen population panels."""
import argparse
import json
from pathlib import Path
import pickle

import numpy as np
from threadpoolctl import threadpool_limits

from population_inference import FLIP_OWNER, evaluate
from population_model_inputs import read_rows
from population_models import RUN
from features import BgBotAnalyzer, native
from benchmark import dump, sha


def verify(main):
    engine = BgBotAnalyzer(eval_level="1ply", cube_vig="ridge")
    with (main/"selection"/"direct_branch.pkl").open("rb") as stream:
        fit = pickle.load(stream)
    report = {}
    for name in ("preroll","replication","confirmation"):
        run = main.parent/f"cube_vig_population_{name}"
        draw = read_rows(run/"draw.jsonl")
        expected = evaluate(draw,fit,settle_certain=True)
        native_vig = {}
        pre_errors, post_errors = [], []
        for row,ref in zip(draw,expected,strict=True):
            cv,owner = row["cube_value"],row["owner"]
            cube = engine.cube_action(row["board"],cv,owner)
            native_vig[row["id"]] = cube.optimal_equity-cube.cubeless_equity
            pre_errors.extend([cube.optimal_equity-ref["cubeful"],cube.cubeless_equity-ref["cubeless"],
                               native_vig[row["id"]]-ref["vig"]])
            post = engine.post_move_analytics(native.flip_board(row["board"]),FLIP_OWNER[owner],cv)
            post_errors.extend([post.cubeless_equity+ref["cubeless"],post.cubeful_equity+ref["cubeful"]])
        labels = [r for r in read_rows(run/"labels"/"labels.jsonl") if r["split"]=="test"]
        error = [native_vig[r["id"]]-r["target_vig"] for r in labels]
        rmse = np.sqrt(np.mean(np.square(error)))
        benchmark = json.loads((run/"exact_scores.json").read_bytes())["scores"]["direct"]["vig_rmse"]
        pre,post = (max(map(abs,x)) for x in (pre_errors,post_errors))
        if max(pre,post,abs(rmse-benchmark))>3e-6:
            raise ValueError(f"{name}: maximum errors {pre=}, {post=}; held-out {rmse=} vs {benchmark}")
        report[name] = dict(positions=len(draw),test_size=len(labels),max_preroll_error=pre,
                            max_postmove_error=post,native_vig_rmse=rmse,reference_vig_rmse=benchmark)
    # In normal checker play the original parent chooses the cubeless network.
    rows = [r for r in read_rows(main/"draw.jsonl") if r["split"]=="test"]
    moves = [dict(id=r["id"],board=native.flip_board(r["board"]),perspective="post_move",
                  cube_value=r["cube_value"],owner=FLIP_OWNER[r["owner"]],
                  parent_board=r["predecessor"]["parent_board"]) for r in rows]
    expected = evaluate(moves,fit,settle_certain=True,add_to_checker_base=True)
    max_error = 0.
    for row,m,ref in zip(rows,moves,expected,strict=True):
        d1,d2 = row["predecessor"]["dice"]
        result = engine.checker_play(m["parent_board"],d1,d2,m["cube_value"],m["owner"])
        found = next(play for play in result.moves if play.board==m["board"])
        max_error = max(max_error,abs(found.equity-ref["cubeful"]),abs(found.cubeless_equity-ref["cubeless"]))
    if max_error>3e-6:
        raise ValueError(f"Parent-selected checker differs by {max_error}")
    report["checker"] = dict(positions=len(rows),max_error=max_error)
    report["native_sha256"] = sha(Path(native.__file__))
    out=main.parent/"cube_vig_native_port"
    out.mkdir(exist_ok=True)
    dump(out/"public_api_parity.json",report)
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main",type=Path,default=RUN)
    with threadpool_limits(1):
        verify(parser.parse_args().main)
