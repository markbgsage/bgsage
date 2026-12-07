"""Audit pre-roll sampling, old training membership and independently archived reference coverage.

Use 'coverage' before model selection. 'depth' compares only reference labels after completion.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from preroll_population import OUT, REPO, FLIP_OWNER, TARGET_SIZES, flipped, read, sha, write_lines


def physical(board):
    return bytes(v + 15 for v in min(board, flipped(board)))


def position(board, owner, cv):
    return bytes(v + 15 for v in board), owner, cv


def race(b):
    return not (b[0] or b[25]) and max(i for i,v in enumerate(b[1:25],1) if v>0) <= min(
        i for i,v in enumerate(b[1:25],1) if v<0)


def desc(rows):
    n = len(rows)
    grouped = Counter(r["group"] for r in rows)
    dist = Counter(r["network"] for r in rows)
    return dict(n=n, games=len(grouped), largest_game_contribution=max(grouped.values()),
                race=sum(race(r["board"]) for r in rows), specialist=sum(v for k,v in dist.items() if k.startswith("bg_")),
                first_turn_after_opening=sum(r["turn"] == 1 for r in rows),
                entered_after_dance=sum(r["predecessor"]["dance"] for r in rows),
                entered_after_forced=sum(r["predecessor"]["forced"] for r in rows),
                cube_value=dict(Counter(r["cube_value"] for r in rows)),
                owner=dict(Counter(r["owner"] for r in rows)), network=dict(sorted(dist.items())))


def census(rows):
    return {k:desc([r for r in rows if k=="all" or r["split"]==k]) for k in ("all", *TARGET_SIZES)}


def old_membership(draw, oldpath, test_export=None):
    seen = defaultdict(set)
    parents = set()
    endpoints = set()
    games = set()
    wanted = {position(r["board"], r["owner"], r["cube_value"]) for r in draw}
    historical_splits = defaultdict(set)
    with oldpath.open(encoding="utf-8-sig") as stream:
        for line in stream:
            r = json.loads(line)
            b = r["board"]
            if r["split"] == "train":
                games.add(r["group"])
                endpoints.add(physical(b))
                if r["parent_board"]:
                    parents.add(physical(r["parent_board"]))
            if r["away1"] or r["away2"] or not r["jacoby"] or not r["beaver"]:
                continue
            owner = r["owner"]
            if r["perspective"] == "post_move":
                b = flipped(b)
                owner = FLIP_OWNER[owner]
            key = position(b,owner,r["cube_value"])
            if key in wanted:
                historical_splits[key].add(r["split"])
                if r["split"] == "train":
                    seen[key].add(r["source"])
    if test_export is not None:
        rows = []
        for r in draw:
            if r["split"] == "test":
                prior = historical_splits.get(position(r["board"], r["owner"], r["cube_value"]), set())
                rows.append({"id":r["id"], "state_key":r["sampling_state_id"],
                             **{"old_" + split:split in prior for split in TARGET_SIZES}})
        write_lines(test_export, rows)
    result = {}
    for s in TARGET_SIZES:
        part = [r for r in draw if r["split"]==s]
        exact = [seen.get(position(r["board"],r["owner"],r["cube_value"]),set()) for r in part]
        archive_membership = [historical_splits.get(position(r["board"], r["owner"], r["cube_value"]), set())
                              for r in part]
        result[s] = {
            "exact_occurrences_by_old_split":{split:sum(split in ss for ss in archive_membership) for split in TARGET_SIZES},
            "no_exact_occurrence_in_old_archive":sum(not ss for ss in archive_membership),
            "n":len(part), "same_source_game":sum(r["group"] in games for r in part),
            "same_timed_unlimited_state_roller_stake_owner_rules":sum(bool(v) for v in exact),
            "also_in_old_sources":dict(Counter(src for sources in exact for src in sources)),
            "physical_endpoint_any_score_ignoring_stake_rules":sum(physical(r["board"]) in endpoints for r in part),
            "physical_endpoint_or_parent_any_score":sum(physical(r["board"]) in endpoints or physical(r["board"]) in parents for r in part),
        }
    return result


def old_reference(draw, path):
    # Match both the parent (including rolled dice) and the actually reached child, retaining only full survivors.
    wanted = defaultdict(list)
    for r in draw:
        p = r["predecessor"]
        wanted[(tuple(p["parent_board"]),tuple(sorted(p["dice"])),FLIP_OWNER[r["owner"]],r["cube_value"])].append(r)
    raw = json.loads(gzip.decompress(path.read_bytes()))
    result = {}
    direct = {}
    cube_visits = {(r["seed"],r["turn"]):r for r in draw}
    for d in raw["decisions"]:
        if d["kind"] == "cube" and d["tier"] == "rollout" and d["eval_level"] == "Rollout":
            r = cube_visits.get((d["seed"],d["turn"]))
            if r is not None:
                assert r["board"] == d["board"] and r["owner"] == d["cube_owner"] and r["cube_value"] == d["cube_value"]
                assert r["can_offer"] and d["equity_dp"] == 1.
                # The stored DT already includes any profitable beaver under the source rules.
                optimal = max(d["equity_nd"], min(d["equity_dt"], d["equity_dp"]))
                q = d["probs"]
                direct[r["id"]] = dict(id=r["id"],split=r["split"],group=r["group"],archive_key=d["key"],
                                       deeper_cf=optimal,deeper_cubeful_policy_cl=2*q[0]-1+q[1]+q[2]-q[3]-q[4],
                                       saved_cl_se=None)

        if d["kind"] != "checker" or d["tier"] != "rollout":
            continue
        key = (tuple(d["board"]),tuple(sorted(d["dice"])),d["cube_owner"],d["cube_value"])
        if key not in wanted:
            continue
        moves = {tuple(m["board"]): (idx,m) for idx,m in enumerate(d["moves"],1) if m["eval_level"]=="Rollout"}
        for r in wanted[key]:
            data = moves.get(tuple(flipped(r["board"])))
            if data is None:
                continue
            rank,m = data
            oid = r["id"]
            assert oid not in result
            result[oid] = dict(id=oid,split=r["split"],group=r["group"],archive_key=d["key"],
                               archive_seed=d["seed"],archive_turn=d["turn"],reference_rank=rank,
                               same_original_game_and_turn=(d["seed"],d["turn"])==(r["seed"],r["turn"]-1),
                               deeper_cf=-m["equity"],deeper_cubeful_policy_cl=-m["cubeless_equity"],
                               saved_cl_se=m.get("std_error"))
    return ([result[r["id"]] for r in draw if r["id"] in result],
            [direct[r["id"]] for r in draw if r["id"] in direct])


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n",encoding="utf-8")


def coverage(out):
    draw, frame = read(out/"draw.jsonl"), read(out/"frame.jsonl")
    sets = {s:{r["sampling_state_id"] for r in draw if r["split"]==s} for s in TARGET_SIZES}
    games = {s:{r["group"] for r in frame if r["split"]==s} for s in TARGET_SIZES}
    assert sum(map(len,games.values())) == len(set.union(*games.values()))
    occurrence = Counter(r["sampling_state_id"] for r in frame)
    representative = {r["sampling_state_id"]:r for r in frame}
    train_frame_states = {r["sampling_state_id"] for r in frame if r["split"] == "train"}
    for r in draw:
        assert abs(r["inclusion_probability"]*r["inverse_probability_weight"] - 1.) < 1e-12
    for split,n in TARGET_SIZES.items():
        assert abs(sum(r["inverse_probability_weight"] for r in draw if r["split"]==split)
                   - sum(r["split"]==split for r in frame)) < 1e-6
    source = REPO/"data/money_benchmark/benchmark.json.gz"
    refs, direct = old_reference(draw,source)
    write_lines(out/"deeper_cube_reference_overlap.jsonl",direct)
    write_lines(out/"deeper_reference_overlap.jsonl",refs)
    refs_by_id = {r["id"]:r for r in refs}
    refids = set(refs_by_id)
    coincident = [r["deeper_cf"]-refs_by_id[r["id"]]["deeper_cf"] for r in direct if r["id"] in refids]
    old = REPO/"logs/cube_vig/dataset.jsonl"
    oldtrain = old_membership(draw, old, out/"old_archive_test_membership.jsonl")
    d = {"sampling":census(draw),"census":census(frame),
         "distinct_draw_state_intersections":{f"{s}/{t}":len(sets[s]&sets[t]) for s,t in
                                             (("train","validation"),("train","test"),("validation","test"))},
         "split_game_counts":{k:len(gs) for k,gs in games.items()},
         "heldout_occurrences_matching_population_train_draw":sum(r["split"]=="test" and r["sampling_state_id"] in sets["train"] for r in draw),
         "heldout_occurrences_matching_population_train_frame":sum(r["split"]=="test" and r["sampling_state_id"] in train_frame_states for r in draw),
         "frequent_states":[dict(id=representative[k]["id"],state_id=k,occurrences=v,draws=sum(r["sampling_state_id"]==k for r in draw),
                                 representative_turn=representative[k]["turn"]) for k,v in occurrence.most_common(12)],
         "old_training_membership":oldtrain, "exact_3p_reference_overlap":census([r for r in draw if r["id"] in refids]),
         "coverage_by_split":{k:dict(exact=sum(r["split"]==k for r in refs),same_game_turn=sum(r["split"]==k and r["same_original_game_and_turn"] for r in refs),
                                     eligible_draw=n) for k,n in TARGET_SIZES.items()},
         "input_hashes":{str(p.relative_to(REPO)):sha(p) for p in [out/"draw.jsonl",out/"frame.jsonl",old,source]},
         "direct_cube_3p":{"count_by_split":dict(Counter(r["split"] for r in direct)),
                           "additional_by_split":dict(Counter(r["split"] for r in direct if r["id"] not in refids)),
                           "also_in_checker_panel":len(coincident),
                           "max_abs_direct_vs_flipped_checker_cf":max(map(abs,coincident))},
         "test_membership_sha256":sha(out/"old_archive_test_membership.jsonl"),
         "reference_overlap_sha256":sha(out/"deeper_reference_overlap.jsonl"),
         "direct_cube_overlap_sha256":sha(out/"deeper_cube_reference_overlap.jsonl")}
    save(out/"sample_qa.json",d)
    print(json.dumps({k:d[k] for k in ("coverage_by_split","old_training_membership")}))


def agreement(rows):
    # All comparisons here use reference values only. Error is the new minus old estimate.
    groups = sorted({r["group"] for r in rows})
    ix = {g:i for i,g in enumerate(groups)}
    sums = np.zeros((len(groups),4))
    policy = []
    for r in rows:
        error = r["target_cf"]-r["deeper_cf"]
        sums[ix[r["group"]]] += [1.,error,abs(error),error*error]
        policy.append(r["target_cl"] - r["deeper_cubeful_policy_cl"])
    standard_errors = [r["saved_cl_se"] for r in rows if r["saved_cl_se"] is not None]
    total = sums.sum(axis=0)
    rg = np.random.default_rng(7861)
    batch = sums[rg.integers(len(groups),size=(5000,len(groups)))].sum(axis=1)
    return {"n":len(rows), "games":len(groups), "cf_new_minus_archive":float(total[1]/total[0]),
            "cf_rmse":float(np.sqrt(total[3]/total[0])), "cf_mae":float(total[2]/total[0]),
            "bias_game_bootstrap_95":np.quantile(batch[:,1]/batch[:,0],[.025,.975]).tolist(),
            "rmse_game_bootstrap_95":np.quantile(np.sqrt(batch[:,3]/batch[:,0]),[.025,.975]).tolist(),
            "true_cl_minus_deeper_cubeful_policy_cl":float(np.mean(policy)),
            "mean_old_cl_se":float(np.mean(standard_errors)) if standard_errors else None}


def depth(out):
    # Only complete reference bundles can enter this comparison.
    draw = read(out/"draw.jsonl")
    labels = {r["id"]:r for r in read(out/"labels"/"labels.jsonl")}
    if len(labels)!=len(draw) or len(draw)!=sum(TARGET_SIZES.values()):
        raise ValueError("Population reference incomplete")
    data = {}
    for name,path in (("checker","deeper_reference_overlap.jsonl"),("direct_cube","deeper_cube_reference_overlap.jsonl")):
        refs = read(out/path)
        depth_data = [{**r,**labels[r["id"]]} for r in refs]
        data[name] = {s:agreement([r for r in depth_data if s=="all" or r["split"]==s])
                      for s in ("all", *TARGET_SIZES)}
    save(out/"depth_reference_qa.json",{"label_sha256":sha(out/"labels"/"labels.jsonl"),
                                        "overlap_sha256":sha(out/"deeper_reference_overlap.jsonl"),"agreement":data})
    print(json.dumps(data["checker"]["test"]))



def beaver_response(out):
    """Check whether the native benchmark's automatic acceptance affects any optimal root equity."""
    dataset = read(out/"dataset.jsonl")
    metadata = json.loads((out/"label_manifest.json").read_bytes())
    assert len(dataset) == metadata["rows"] and sha(out/"dataset.jsonl") == metadata["outputs"]["dataset.jsonl"]
    result = {}
    for split in ["all", *dict.fromkeys(r["split"] for r in dataset)]:
        rows = [r for r in dataset if split == "all" or r["split"] == split]
        hypothetical = offered = changed = 0
        largest_effect = 0.0
        ids = []
        for r in rows:
            if not r["beaver"] or not r["can_offer"]:
                continue
            nd, dt = r["equity_nd"], r["equity_dt"]
            current_offer = min(1., dt, 2*dt)
            optional_offer = min(1., dt, max(-2., 2*dt))
            hypothetical += int(optional_offer > current_offer + 1e-8)
            offered += int(current_offer > nd and dt < 0)
            assert abs(max(nd, current_offer)-r["target_cf"]) < 1e-7
            effect = max(nd, optional_offer) - r["target_cf"]
            if effect > 1e-7:
                changed += 1
                ids.append(r["id"])
            largest_effect = max(largest_effect, effect)
        result[split] = dict(n=len(rows), automatic_beavers_chosen=offered,
                             hypothetical_offer_values_changed=hypothetical,
                             optimal_equities_changed=changed, max_optimal_equity_change=largest_effect,
                             affected_occurrences=ids)
    save(out/"beaver_response_qa.json", {"dataset_sha256":sha(out/"dataset.jsonl"), "by_split":result})
    print(json.dumps(result["all"]))


def replication(out):
    import os
    import random
    os.environ.setdefault("BGSAGE_BUILD_DIR",str(REPO/"build"))
    from features import native
    from bgsage import STARTING_BOARD, possible_moves

    manifest = json.loads((out/"manifest.json").read_bytes())
    frame = read(out/"frame.jsonl")
    draw = read(out/"draw.jsonl")
    protocol = manifest["protocol"]
    prefix = protocol.get("group_prefix", "replication")
    draw_size = protocol.get("draw_size", 96)
    draw_key = protocol.get("draw_key", "replication-draw-v1")
    game_key = protocol.get("game_seed_key", prefix+"-game-v1")
    from replication_games import digest_key
    assert len(manifest["source_games"]) == protocol["game_count"]
    expected_draw = sorted(frame, key=lambda r: digest_key([draw_key,r["id"]]))[:draw_size]
    assert expected_draw == draw
    draws = {(r["group"],r["turn"]) for r in frame}
    primary = read(OUT/"draw.jsonl")
    primary_train = {r["sampling_state_id"] for r in primary if r["split"]=="train"}
    primary_test = {r["sampling_state_id"] for r in primary if r["split"]=="test"}
    audited_turns = set()
    splits = Counter()
    for name,digest in manifest["source_games"].items():
        path = out/"games"/name
        assert sha(path)==digest
        g = json.loads(path.read_bytes())
        expected_seed = int.from_bytes(digest_key([game_key,protocol["game_master_seed"],g["game"]])[:8],"big")
        assert expected_seed == g["seed"]
        rng = random.Random(g["seed"])
        for roll in g["opening"]:
            assert roll==[rng.randint(1,6),rng.randint(1,6)]
        assert all(d[0]==d[1] for d in g["opening"][:-1]) and g["opening"][-1][0]!=g["opening"][-1][1]
        a,b = g["opening"][-1]
        seat = 1 if a>b else 2
        splits[f"opening_seat_{seat}"] += 1
        board,cv,holder = list(STARTING_BOARD),1,0
        final = None
        for i,t in enumerate(g["turns"]):
            group = f"{prefix}/{g['game']:03d}"
            assert board==t["board"] and seat==t["player"] and cv==t["cube_value"]
            assert t["owner"]==("centered" if holder==0 else "player" if holder==seat else "opponent")
            assert t["can_offer"] == (i>0 and holder in (0,seat))
            if i:
                assert (group,i) in draws
                audited_turns.add((group,i))
            action=t["action"]
            if action in ("double_pass","beaver_pass"):
                assert t["can_offer"] and i==len(g["turns"])-1 and "dice" not in t
                final=(seat,cv) if action=="double_pass" else (3-seat,cv*2)
                break
            if action in ("double_take","beaver_take"):
                assert t["can_offer"]
                cv *= 2 if action=="double_take" else 4
                holder=3-seat
            assert t["checker_stake"]==cv
            dice=sorted([a,b],reverse=True) if not i else [rng.randint(1,6),rng.randint(1,6)]
            assert dice==t["dice"] and t["post"] in (possible_moves(board,*dice) or [board])
            over=native.check_game_over(t["post"])
            if over:
                assert over>0 and i==len(g["turns"])-1 and over==t["terminal_multiplier"]
                final=(seat,cv*(over if holder else 1))
                break
            seat,board=3-seat,native.flip_board(t["post"])
        assert final==(g["winner"],g["points"])
    assert audited_turns==draws and {r["split"] for r in draw}=={"test"}
    assert len(draw)==manifest["draw"]==draw_size and len(frame)==manifest["frame"]
    old=old_membership(draw,REPO/"logs/cube_vig/dataset.jsonl")["test"]
    result=dict(frame=desc(frame),draw=desc(draw),opening_and_result_checks=dict(splits),
                draw_matching_primary_training=sum(r["sampling_state_id"] in primary_train for r in draw),
                draw_matching_primary_test=sum(r["sampling_state_id"] in primary_test for r in draw),
                draw_matching_older_training=old,seeded_games_checked=len(manifest["source_games"]),
                verified_eligible_turns=len(audited_turns))
    if prefix != "replication":
        earlier = {r["sampling_state_id"] for r in read(REPO/"logs/cube_vig_population_replication/draw.jsonl")}
        result["draw_matching_first_replication"] = sum(r["sampling_state_id"] in earlier for r in draw)
    save(out/"sample_qa.json",result)
    print(json.dumps({k:v for k,v in result.items() if k not in ("frame","draw")}))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("coverage","depth","replication","beaver_response"))
    p.add_argument("--out",type=Path,default=OUT)
    a = p.parse_args()
    {"coverage":coverage,"depth":depth,"replication":replication,"beaver_response":beaver_response}[a.action](a.out)

