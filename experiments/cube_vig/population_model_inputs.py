"""Label-blind 1P inputs for the ordinary unlimited pre-roll vig experiment."""
from pathlib import Path
import json

import numpy as np

from features import OWNERS, PROB_NAMES, REFERENCE_MODEL, REPO, SMALL_NAMES, build_features, native, _outcome_limits
from bgsage import BgBotAnalyzer
from bgsage.weights import WeightConfig, bearoff_db_path
from network_routes import build_routes
from benchmark import sha, dump


def read_rows(path):
    with path.open(encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def aggregate(nd, take, can_offer, beaver):
    """take is normalized at the doubled cube. Return current-cube optimal equity."""
    dt = 2 * take
    take_response = np.where(beaver, np.minimum(dt, 2 * dt), dt)
    return np.where(can_offer, np.maximum(nd, np.minimum(1., take_response)), nd)


def build_inputs(rows, *, verify_public=True):
    if not hasattr(native, "post_move_cubeful_equity_1ply"):
        raise ValueError("Select the current engine with BGSAGE_BUILD_DIR before extracting population inputs.")
    for r in rows:
        if (r["perspective"] != "pre_roll" or r["away1"] or r["away2"] or
                r["is_crawford"] or r.get("max_cube_value", 0) or native.check_game_over(r["board"])):
            raise ValueError(f"Expected a nonterminal uncapped unlimited pre-roll state: {r['id']}")
    # Never give an estimator rollout or observed-action fields, even on a labelled input file.
    clean = [{k:r[k] for k in ("id","board","perspective","owner","cube_value","away1","away2",
                                 "is_crawford","jacoby","beaver")} for r in rows]
    raw = build_features(clean)
    safe = build_features(clean, bound_probabilities=True)
    net = build_routes(clean)["network"]
    if any(r.get("network", n) != n for r,n in zip(rows,net)):
        raise ValueError("Unexpected production probability route.")
    result = dict(row_ids=raw["row_ids"], probs=raw["probs"], cl=raw["cubeless"], cube_x=raw["cube_x"],
                  dead=raw["dead"], live=raw["live"], small=safe["small"], board_inputs=raw["board_inputs"],
                  network=net, race=raw["race"], bounded_probs=safe["probs"],
                  bounded_dead=safe["dead"], bounded_live=safe["live"],
                  lo=raw["hard_lower"], hi=raw["hard_upper"], can_offer=np.array([r["owner"] != "opponent" for r in rows]),
                  beaver=np.array([bool(r["beaver"]) for r in rows]), jacoby=np.array([bool(r["jacoby"]) for r in rows]),
                  owner=np.array([{"centered":0,"player":1,"opponent":2}[r["owner"]] for r in rows]))
    limits = np.array([_outcome_limits(r["board"])[:2] for r in rows])
    result["take_lo"] = -limits[:,1].astype(float)
    result["take_hi"] = np.clip(result["cl"], result["take_lo"], limits[:,0])
    for prefix, probs in (("",raw["probs"]),("bounded_",safe["probs"])):
        for index, suffix in ((0., "take_dead"),(1., "take_live")):
            result[prefix+suffix] = np.array([native.cl2cf(p, 2*r["cube_value"], OWNERS["opponent"], index,
                                                           0, 0, False, False) for r,p in zip(rows,probs)])
    result["raw_nd"] = raw["baseline"]
    result["raw_take"] = result["take_dead"] + result["cube_x"]*(result["take_live"]-result["take_dead"])
    result["raw_cf"] = aggregate(result["raw_nd"], result["raw_take"], result["can_offer"], result["beaver"])
    if verify_public:
        weights = WeightConfig.from_model(REFERENCE_MODEL)
        analyzer = BgBotAnalyzer(weights=weights, eval_level="1ply", cubeful=False, cube_vig="janowski")
        strategy = analyzer._analyzer._strategy_1ply
        for i,r in enumerate(rows):
            cube = native.evaluate_cube_decision_unified(
                r["board"], r["cube_value"], OWNERS[r["owner"]], weights.strategy_type, (), (),
                cube_x_override=result["cube_x"][i], jacoby=r["jacoby"], beaver=r["beaver"],
                loaded_strategy=strategy)
            dt = 2*result["raw_take"][i] * (2 if cube["is_beaver"] else 1)
            vals = [cube[key] for key in ("equity_nd", "equity_dt", "optimal_equity", "cubeless_equity")]
            mirrors=[result["raw_nd"][i],dt,result["raw_cf"][i],result["cl"][i]]
            if not np.allclose(vals, mirrors, rtol=0,atol=2e-6):
                raise ValueError((r["id"],vals,mirrors))
    if not all(np.isfinite(v).all() for v in result.values() if v.dtype.kind in "fiu"):
        raise ValueError("Nonfinite model input.")
    return result


def freeze(draw, out):
    out.mkdir(parents=True,exist_ok=True)
    inputs = build_inputs(read_rows(draw))
    path = out/"features.npz"
    tmp = out/"features.tmp.npz"
    np.savez_compressed(tmp, **inputs)
    tmp.replace(path)
    assets = set(WeightConfig.from_model(REFERENCE_MODEL).weight_paths_list) | {bearoff_db_path()}
    dump(out/"features.json", dict(draw_sha256=sha(draw), features_sha256=sha(path),
         binary_sha256=sha(Path(native.__file__)), assets={str(Path(p).name):sha(Path(p)) for p in sorted(assets)},
         small_names=SMALL_NAMES, prob_names=PROB_NAMES, n=len(inputs["cl"]),
         units="All dead/live take endpoints and take_lo/take_hi are divided by the doubled stake. Final CF and ND use the original stake."))
