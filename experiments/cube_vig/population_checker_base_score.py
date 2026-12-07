"""Score canonical, parent-conditioned and additive checker estimates on frozen test games."""
import argparse
import pickle
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from population_inference import FLIP_OWNER, evaluate
from benchmark import dump, sha
from features import BgBotAnalyzer, OWNERS, native
from population_compare import RUN, ordered_labels, rms
from population_exact import forced_settlement
from population_model_inputs import read_rows


def values(cl, cf):
    return dict(cl=cl, cf=cf, vig=cf-cl)


def public_checker(post, source):
    """Evaluate the historical choice with its actual parent and check public move-list parity."""
    analyzer = BgBotAnalyzer(eval_level="1ply", cubeful=True)
    strategy = analyzer._analyzer._inner._strategy_1ply
    cl, cf, errors = [], [], []
    for r, original in zip(post,source,strict=True):
        board, parent = r["board"], r["parent_board"]
        move = strategy.evaluate_board(board,parent)
        cl.append(move["equity"])
        cf.append(native.post_move_cubeful_equity_1ply(
            board,move["probs"],r["cube_value"],OWNERS[r["owner"]],jacoby=True,beaver=True))
        moves = analyzer.checker_play(parent,*original["predecessor"]["dice"],
                                      cube_value=r["cube_value"],cube_owner=r["owner"]).moves
        matches = [m for m in moves if m.board == board]
        if matches:
            m = matches[0]
            errors.append(max(abs(cl[-1]-m.cubeless_equity),abs(cf[-1]-m.equity)))
        elif not original["predecessor"]["dance"] or parent!=board or moves:
            raise ValueError(f"Recorded checker play missing from public move list: {r['id']}")
    if max(errors)>2e-6:
        raise ValueError("Parent-selected estimates differ from public checker play")
    return values(np.array(cl),np.array(cf)),dict(move_list_rows=len(errors),
             dances_without_public_candidate=len(post)-len(errors),max_abs_error=max(errors))


def as_arrays(predictions, rows):
    assert [v["id"] for v in predictions] == [r["id"] for r in rows]
    cl, cf, vig = (np.array([r[k] for r in predictions]) for k in ("cubeless","cubeful","vig"))
    np.testing.assert_allclose(vig,cf-cl,rtol=0,atol=1e-12)
    return values(cl, cf)


def score(run):
    draw = read_rows(run/"draw.jsonl")
    keep = np.array([r["split"]=="test" for r in draw])
    rows = [r for r in draw if r["split"]=="test"]
    labels = ordered_labels(run,rows,"test")
    truth = {k:-np.array([l["target_"+k] for l in labels]) for k in ("cl","cf","vig")}
    post = [dict(id=r["id"],perspective="post_move",board=native.flip_board(r["board"]),
                 parent_board=r["predecessor"]["parent_board"],cube_value=r["cube_value"],
                 owner=FLIP_OWNER[r["owner"]]) for r in rows]
    settlements = [forced_settlement(r["board"],r["owner"],True) for r in rows]
    certain = np.array([s is not None for s in settlements])
    analytical = {k:-np.array([s[k] for s in settlements if s is not None]) for k in truth}
    native_checker,parity = public_checker(post,rows)
    with np.load(run/"models"/"features.npz") as f:
        assert f["row_ids"][keep].tolist() == [r["id"] for r in rows]
        native_canonical = values(-f["cl"][keep],-f["raw_cf"][keep])
        canonical_nets = f["network"][keep]
    with np.load(run/"checker_view"/"features.npz") as f:
        assert f["row_ids"][keep].tolist() == [r["id"] for r in rows]
        np.testing.assert_allclose(native_checker["cf"],-f["raw_cf"][keep],rtol=0,atol=2e-6)
        checker_lo, checker_hi = -f["hi"][keep],-f["lo"][keep]
        checker_nets = f["network"][keep]

    packages = {}
    for name,file in (("transfer_life","winner.pkl"),("direct_ridge","direct_branch.pkl")):
        with (run/"selection"/file).open("rb") as stream:
            packages[name] = pickle.load(stream)
    if packages["transfer_life"]["name"]!="transfer_life" or packages["direct_ridge"]["name"]!="direct":
        raise ValueError("Unexpected model packages")
    output = dict(n=len(rows),games=len({r["group"] for r in rows}),exact_settlements=int(certain.sum()),
        changed_checker_network=int(sum(checker_nets!=canonical_nets)),public_move_parity=parity,
        orientation="All examples are signed for the original checker mover, opposite the pre-roll label.",
        clamp_threshold=1e-6,draw_sha256=sha(run/"draw.jsonl"),labels_sha256=sha(run/"labels"/"labels.jsonl"),
        model_sha256={file:sha(run/"selection"/file) for file in ("winner.pkl","direct_branch.pkl")},scores={})
    for exact in (False,True):
        variants = {}
        for name,raw in (("native_checker",native_checker),("native_canonical",native_canonical)):
            pred = {k:v.copy() for k,v in raw.items()}
            if exact:
                for k in truth:
                    pred[k][certain] = analytical[k]
            variants[name] = pred
        for name,fit in packages.items():
            for treatment,kwargs in (("canonical",{}),("reconditioned",{"use_checker_parent":True}),
                                     ("added",{"add_to_checker_base":True})):
                pred = as_arrays(evaluate(post,fit,settle_certain=exact,**kwargs),rows)
                if exact:
                    for k in truth:
                        np.testing.assert_array_equal(pred[k][certain],analytical[k])
                variants[name+"_"+treatment] = pred
            added = variants[name+"_added"]
            cl = variants["native_checker"]["cl"]
            np.testing.assert_array_equal(added["cl"],cl)
            proposal = cl + variants[name+"_canonical"]["vig"]
            projected = np.clip(proposal,checker_lo,checker_hi)
            if exact:
                projected[certain] = analytical["cf"]
            np.testing.assert_allclose(added["cf"],projected,rtol=0,atol=2e-6)
        def example(i):
            return dict(id=rows[i]["id"],owner=post[i]["owner"],cube=rows[i]["cube_value"],
                        checker_network=str(checker_nets[i]),canonical_network=str(canonical_nets[i]),
                        exact_next=bool(certain[i]),rollout_vig_se=labels[i]["vig_se"],
                        actual={k:v[i] for k,v in truth.items()},
                        forecasts={name:{k:v[i] for k,v in pred.items()} for name,pred in variants.items()})
        table = {}
        influential = set()
        for name,pred in variants.items():
            error = {k:pred[k]-v for k,v in truth.items()}
            entry = {k+"_rmse":rms(e) for k,e in error.items()}
            excess = error["cf"]**2-(variants["native_checker"]["cf"]-truth["cf"])**2
            for field,v in (("abs_vig_error",abs(error["vig"])),("abs_cf_error",abs(error["cf"])),
                            ("excess_cf_squared_error_vs_native_checker",excess)):
                ids = np.argsort(-v)[:3]
                entry["largest_"+field] = [dict(id=rows[i]["id"],value=v[i]) for i in ids]
                influential.update(ids)
            if name.endswith("_added"):
                canonical = variants[name.removesuffix("_added")+"_canonical"]
                delta = abs(pred["vig"]-canonical["vig"])
                entry["clamped_count"] = int(sum(delta>1e-6))
                entry["max_clamp"] = float(max(delta))
                clipped = np.where(delta>1e-6)[0]
                ids = clipped[np.argsort(-delta[clipped])][:5]
                entry["largest_clamps"] = [dict(id=rows[i]["id"],amount=delta[i]) for i in ids]
                influential.update(ids)
            table[name] = entry
        output["scores"]["with_exact_settlement" if exact else "original_base"] = dict(
            estimates=table,examples=[example(i) for i in sorted(influential)])
    dump(run/"checker_view"/"checker_base_scores.json",output)
    return output


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=RUN)
    with threadpool_limits(1):
        result=score(parser.parse_args().run)
    for rule, data in result["scores"].items():
        print(rule,{name:(round(v["vig_rmse"],5),round(v["cf_rmse"],5))
                    for name,v in data["estimates"].items()})
