"""Audit 1P player-perspective consistency on all ordinary unlimited played endpoints.

Positive reported play values always favor the player who made the checker move.
A cube call is made on the flipped board, with the opposite cube ownership.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from features import OWNERS, REFERENCE_MODEL, REPO, native, reference_cube_life
from network_routes import OnePlyRouter
from perspective_timing import FLIP, roller_action
from bgsage import BgBotAnalyzer, WeightConfig

OUT = REPO / "logs" / "cube_vig_population"
TOL = 1e-6


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def stats(a):
    a = np.asarray(a, dtype=float)
    if not len(a):
        return {"n": 0}
    v = np.abs(a)
    return dict(n=len(a), mean=float(a.mean()), mean_abs=float(v.mean()),
                rms=float(np.sqrt(np.mean(a*a))), median_abs=float(np.median(v)),
                p95_abs=float(np.quantile(v,.95)), max_abs=float(v.max()),
                n_abs_gt_1e_6=int(sum(v > TOL)), n_abs_gt_0_005=int(sum(v > .005)),
                n_abs_gt_0_05=int(sum(v > .05)))


def run(population):
    rows = [json.loads(line) for line in (population / "frame.jsonl").read_bytes().splitlines()]
    manifest = json.loads((population / "manifest.json").read_bytes())
    assert sha(population / "frame.jsonl") == manifest["sha256"]["frame.jsonl"]
    provenance = json.loads((REPO / "logs/cube_vig/features.provenance.json").read_bytes())
    assert sha(native.__file__) == provenance["binary_sha256"]
    for path, expected in provenance["inputs"].items():
        assert sha(REPO / path) == expected

    analyzer = BgBotAnalyzer(weights=WeightConfig.from_model(REFERENCE_MODEL), eval_level="1ply", cubeful=True,
                             cube_vig="janowski")
    strategy = analyzer._analyzer._inner._strategy_1ply
    router = OnePlyRouter()

    @lru_cache(maxsize=4096)
    def next_cube(board, cube_value, next_owner):
        return analyzer.cube_action(native.flip_board(board), cube_value, next_owner, jacoby=True, beaver=True)

    endpoints, best_changes, terminal_alternatives = [], [], []
    largest_rank_changes = {}
    n_candidates = 0
    for row in rows:
        board, parent, owner = row["board"], row["parent_board"], row["owner"]
        next_owner, cube = FLIP[owner], row["cube_value"]
        plays = analyzer.checker_play(parent, *row["dice"], cube, owner, jacoby=True, beaver=True).moves
        assert len(plays) == row["legal_count"]
        n_candidates += len(plays)
        scores = []
        played = []
        for move in plays:
            b = move.board
            check = float(move.equity)
            code = native.check_game_over(b)
            if code:
                assert b != board and code > 0
                settle = 1. if owner == "centered" else float(code)
                terminal_alternatives.append(check - settle)
                scores.append([check, settle, settle, settle])
                continue
            # Evaluate the native raw probabilities; public Probabilities may
            # apply nested-marginal rounding after equity has been calculated.
            probs = strategy.evaluate_board(b, parent)["probs"]
            inv = native.invert_probs_py(probs)
            race = native.is_race(b)
            pp, op = native.pip_counts(b)
            x = reference_cube_life(race, op, pp)
            nd, opt, action, _, _ = roller_action(inv, next_owner, row, x)
            nxt = next_cube(tuple(b), cube, next_owner)
            scores.append([check, -opt, -nxt.equity_nd, -nxt.optimal_equity])
            if b == board:
                own_x = reference_cube_life(race, pp, op)
                own_nd = native.cl2cf(probs, cube, OWNERS[owner], own_x, jacoby=True)
                endpoint_probs = strategy.evaluate_board(b,b)["probs"]
                public_inv = native.invert_probs_py(endpoint_probs)
                end_nd, end_opt, _, _, _ = roller_action(public_inv, next_owner, row, x)
                slot = router.slot({"perspective":"post_move", "board":b, "parent_board":b})
                next_route, next_net, _ = router.names[slot]
                parent_net = row["network"]
                played.append(dict(
                    id=row["id"], split=row["split"], owner=owner, cube=cube, race=race,
                    parent_route=row["route"], next_route=next_route,
                    parent_network=parent_net, next_network=next_net,
                    route_changed=(row["route"] != next_route), net_changed=(parent_net != next_net),
                    checker=check, neg_matched_nd=-nd, neg_matched_opt=-opt,
                    neg_public_nd=-nxt.equity_nd, neg_public_opt=-nxt.optimal_equity,
                    action=action, public_action=nxt.optimal_action, prob_change=max(abs(a-z) for a,z in zip(probs,endpoint_probs)),
                    public_checker_parity_error=check-own_nd,
                    fixed_nd_flip_error=own_nd+nd,
                    public_nd_reconstruction_error=end_nd-nxt.equity_nd,
                    public_opt_reconstruction_error=end_opt-nxt.optimal_equity,
                    matched_option=opt-nd, public_option=nxt.optimal_equity-nxt.equity_nd,
                    route_gap=check+nxt.equity_nd, total_gap=check+nxt.optimal_equity,
                    efficiency_flip_error=own_x-x))
        assert len(played) == 1
        endpoints.append(played[0])
        if len(plays)>1:
            matrix = np.asarray(scores)
            # All alternatives are mover values. Strict improvement at the original
            # best avoids counting ties (including equally winning pass branches).
            public_nd_top = matrix[:,2].argmax()
            best_changes.append(dict(
                matched_option_gain=float(matrix[:,1].max()-matrix[0,1]),
                endpoint_nd_gain=float(matrix[:,2].max()-matrix[0,2]),
                endpoint_opt_gain=float(matrix[:,3].max()-matrix[0,3]),
                option_gain_from_endpoint_nd_best=float(matrix[:,3].max()-matrix[public_nd_top,3]),
                ))
            for index, field in enumerate(("matched_option_gain", "endpoint_nd_gain", "endpoint_opt_gain"), 1):
                gain = best_changes[-1][field]
                if gain > largest_rank_changes.get(field, {}).get("gain", TOL):
                    new_best = int(matrix[:, index].argmax())
                    largest_rank_changes[field] = {
                        "id": row["id"], "gain": gain, "parent_board": parent, "dice": row["dice"],
                        "owner": owner, "cube_value": cube, "public_best_board": plays[0].board,
                        "alternative_best_board": plays[new_best].board,
                        "public_scores_old_new": matrix[[0,new_best],0].tolist(),
                        "alternative_scores_old_new": matrix[[0,new_best],index].tolist(),
                    }
    metrics = ("public_checker_parity_error", "fixed_nd_flip_error", "efficiency_flip_error",
               "public_nd_reconstruction_error","public_opt_reconstruction_error",
               "matched_option", "public_option", "route_gap", "total_gap", "prob_change")
    def subset_summary(subset):
        return {k:stats([r[k] for r in subset]) for k in metrics}
    groups = {"all":endpoints}
    groups["same_physical_network"] = [r for r in endpoints if not r["net_changed"]]
    groups["different_physical_network"] = [r for r in endpoints if r["net_changed"]]
    for owner in FLIP:
        groups["mover_cube_"+owner] = [r for r in endpoints if r["owner"] == owner]
    for partition in ("train","validation","test"):
        groups[partition] = [r for r in endpoints if r["split"] == partition]
    example_ids = {}
    for label, key in (("largest_policy_gap","total_gap"),("largest_route_gap","route_gap"),
                       ("largest_matched_option","matched_option")):
        example_ids[label] = max(endpoints, key=lambda r:abs(r[key]))
    option_only = [r for r in endpoints if not r["net_changed"] and r["matched_option"]>.005]
    if option_only:
        example_ids["same_network_option"] = max(option_only, key=lambda r:r["matched_option"])
    route_counts = Counter(r["parent_network"]+" -> "+r["next_network"] for r in groups["different_physical_network"])
    # Check the decomposition against the actual app entry points on every played move.
    for r in endpoints:
        for k in ("fixed_nd_flip_error", "efficiency_flip_error", "public_checker_parity_error",
                  "public_nd_reconstruction_error", "public_opt_reconstruction_error"):
            assert abs(r[k]) < TOL, (r["id"], k, r[k])
        assert abs(r["route_gap"] + r["public_option"] - r["total_gap"]) < TOL
        if not r["net_changed"]:
            assert abs(r["route_gap"]) < TOL
        if r["owner"] == "player":
            assert r["matched_option"] == r["public_option"] == 0
    assert all(abs(error) < TOL for error in terminal_alternatives)
    action_name = {"No Double":"no_double", "Double/Take":"double_take",
                   "Double/Pass":"double_pass", "Double/Beaver":"double_beaver"}
    action_transitions = Counter((r["action"], action_name[r["public_action"]]) for r in endpoints)
    result = dict(frame_sha256=manifest["sha256"]["frame.jsonl"], binary_sha256=sha(native.__file__),
         analyzer_py_sha256=sha(Path(__import__("bgsage.analyzer", fromlist=[""]).__file__)),
         script_sha256=sha(__file__), occurrences=len(endpoints), candidates=n_candidates,
         terminal_alternatives=stats(terminal_alternatives),
         changed_nominal_slot=sum(r["route_changed"] for r in endpoints),
         changed_physical_network=sum(r["net_changed"] for r in endpoints),
         physical_network_transitions=dict(route_counts.most_common()),
         matched_to_public_action={f"{a} -> {b}":n for (a,b), n in action_transitions.items()},
         largest_strict_rerank_examples=largest_rank_changes,
         matched_next_actions=dict(Counter(r["action"] for r in endpoints)),
         public_next_actions=dict(Counter(r["public_action"] for r in endpoints)),
         group_results={s:subset_summary(rr) for s,rr in groups.items()},
         signed_gap_definitions={"route_gap":"public checker + public next ND",
                                 "total_gap":"public checker + public next optimum",
                                 "matched_option":"next optimum minus next ND, using checker-parent probs",
                                 "public_option":"next optimum minus next ND, using public endpoint probs"},
         strict_top_changes={k: stats([r[k] for r in best_changes]) for k in best_changes[0]},
         examples={k:{**r, **{field:next(z for z in rows if z["id"]==r["id"])[field]
                              for field in ("board","parent_board","dice")}} for k,r in example_ids.items()})
    output = population / "perspective_population.json"
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(result, indent=2),encoding="utf-8")
    temp.replace(output)
    print(json.dumps({k:result[k] for k in ("occurrences","candidates","changed_nominal_slot","changed_physical_network",
                                            "matched_next_actions","public_next_actions","strict_top_changes")}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--population", type=Path, default=OUT)
    run(parser.parse_args().population)
