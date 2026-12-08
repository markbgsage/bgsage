"""Use the checker's actual parent-routed probabilities on the same pre-roll observations."""
import argparse
from pathlib import Path

import numpy as np

from benchmark import DEFAULT_RUN, dump, sha
from features import (BgBotAnalyzer, OWNERS, REFERENCE_MODEL, SMALL_NAMES, WeightConfig, _board_probabilities, _endpoints,
                      _limits, _outcome_limits, native, reference_cube_life)
from network_routes import OnePlyRouter
from population_model_inputs import aggregate, read_rows


def checker_inputs(rows, f):
    """Update fresh inputs for supplied predecessor boards and check the sign against native scoring."""
    old_pro = f["probs"].copy()
    old_net = f["network"].copy()
    # This copy may now contain a network with a longer name than any endpoint route.
    f["network"] = f["network"].astype(object)
    engine = BgBotAnalyzer(weights=WeightConfig.from_model(REFERENCE_MODEL), eval_level="1ply", cubeful=False,
                           cube_vig="janowski")
    strategy = engine._analyzer._strategy_1ply
    router = OnePlyRouter()
    native_checker = []
    for i,r in enumerate(rows):
        board, owner, cv = r["board"], r["owner"], r["cube_value"]
        post = native.flip_board(board)
        parent = r["predecessor"]["parent_board"]
        prev_owner = {"centered":"centered","opponent":"player","player":"opponent"}[owner]
        move_p = strategy.evaluate_board(post, parent)["probs"]
        x = reference_cube_life(bool(f["race"][i]), *native.pip_counts(board))
        native_checker.append(native.post_move_cubeful_equity_1ply(
            post, move_p, cv, OWNERS[prev_owner], jacoby=r["jacoby"], beaver=r["beaver"], cube_x_override=x))
        p = native.invert_probs_py(move_p)
        outcome = _outcome_limits(board)
        bounded_p = _board_probabilities(p, outcome[0], outcome[1], 0)
        f["network"][i] = router.names[router.slot(
            dict(perspective="post_move",board=post,parent_board=parent))][1]
        cl = 2*p[0]-1+p[1]+p[2]-p[3]-p[4]
        f["cl"][i], f["cube_x"][i] = cl, x
        for key, q in (("",p), ("bounded_",bounded_p)):
            f[key+"probs"][i] = q
            dead,live = _endpoints(q,cv,OWNERS[owner],0,0,False,r["jacoby"])
            f[key+"dead"][i], f[key+"live"][i] = dead,live
            dt_dead,dt_live = _endpoints(q,2*cv,OWNERS["opponent"],0,0,False,False)
            f[key+"take_dead"][i], f[key+"take_live"][i] = dt_dead,dt_live
        _, _, guard_lo, guard_hi, *_ = _limits(outcome,0,cv,owner,0,0,False,
                                              r["jacoby"] and owner=="centered",cl)
        f["lo"][i], f["hi"][i] = guard_lo,guard_hi
        f["take_lo"][i] = -float(outcome[1])
        f["take_hi"][i] = np.clip(cl,-outcome[1],outcome[0])
        small = f["small"][i]
        small[:5] = bounded_p
        dead,live = f["bounded_dead"][i],f["bounded_live"][i]
        for name,value in (("cubeless", 2*bounded_p[0]-1+bounded_p[1]+bounded_p[2]-bounded_p[3]-bounded_p[4]),
                           ("dead",dead),("live",live),("live_minus_dead",live-dead)):
            small[SMALL_NAMES.index(name)] = value
    f["network"] = f["network"].astype(str)
    f["raw_nd"] = f["dead"] + f["cube_x"]*(f["live"]-f["dead"])
    f["raw_take"] = f["take_dead"] + f["cube_x"]*(f["take_live"]-f["take_dead"])
    f["raw_cf"] = aggregate(f["raw_nd"], f["raw_take"], f["can_offer"], f["beaver"])
    err = np.abs(f["raw_cf"]+np.array(native_checker))
    if err.max() > 2e-6:
        raise ValueError(f"Checker sign parity failed: {err.max():.8f}")
    return dict(changed_weights=int((old_net!=f["network"]).sum()),rows=len(rows),
         changed_probabilities=int((np.abs(old_pro-f["probs"]).max(axis=1)>1e-6).sum()),
         max_native_checker_sign_error=err.max(),
         orientation="Predictions use roller sign. Negate once for the player who made the checker move.")


def build(run):
    rows = read_rows(run/"draw.jsonl")
    with np.load(run/"models"/"features.npz", allow_pickle=False) as z:
        f = dict(z)
    if f["row_ids"].tolist() != [r["id"] for r in rows]:
        raise ValueError("Draw changed since feature extraction")
    summary = checker_inputs(rows, f)
    out = run/"checker_view"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/"features.npz",**f)
    dump(out/"inputs.json",dict(draw_sha256=sha(run/"draw.jsonl"),features_sha256=sha(out/"features.npz"),**summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",type=Path,default=DEFAULT_RUN.parent/"cube_vig_population_preroll")
    build(parser.parse_args().run)
