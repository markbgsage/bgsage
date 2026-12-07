"""Replay complete source games and freeze a uniform sample of pre-roll visits."""
import argparse
from collections import Counter
import heapq
import json
import random

from large_games import (OUT, PANELS, REPO, OnePlyRouter, Path, STARTING_BOARD,
                         digest_key, native, owner_for, possible_moves, sha, state_id,
                         write_frozen, write_lines)


def replay(g, panel, group, router, probability, actions):
    turns = g["turns"]
    seed = int.from_bytes(digest_key([panel.game_key, panel.dice_seed, g["game"]])[:8], "big")
    assert seed == g["seed"]
    rng = random.Random(seed)
    for opening in g["opening"]:
        assert opening == [rng.randint(1,6), rng.randint(1,6)]
    a, b = g["opening"][-1]
    assert all(x == y for x,y in g["opening"][:-1]) and a != b
    seat, board, cube, holder = (1 if a>b else 2), list(STARTING_BOARD), 1, 0
    for index, event in enumerate(turns):
        owner = owner_for(seat, holder)
        legal_offer = bool(index and owner != "opponent")
        assert event["board"] == board and event["owner"] == owner and event["player"] == seat
        assert event["cube_value"] == cube and event["turn"] == index and event["can_offer"] == legal_offer
        if index:
            prior = turns[index-1]
            rid = f"{group}/turn/{index}/cube"
            row = dict(id=rid, root_id=rid, group=group, cluster=group, seed=seed, turn=index, player=seat,
                       split=panel.name.removeprefix("large-"), source=f"{panel.name}_s11r2_2p",
                       away1=0, away2=0, is_crawford=False, jacoby=True, beaver=True,
                       perspective="pre_roll", kind="cube", board=board, parent_board=None, owner=owner,
                       cube_value=cube, can_offer=legal_offer, action=event["action"],
                       eligible_turns_in_game=len(turns)-1, inclusion_probability=probability,
                       inverse_probability_weight=1/probability,
                       predecessor=dict(id=f"{group}/turn/{index-1}/checker", parent_board=prior["board"],
                                        dice=prior["dice"], forced=prior["forced"], dance=prior["dance"]))
            slot = router.slot(row)
            route, network, _ = router.names[slot]
            row.update(route=route, network=network, route_slot=int(slot), sampling_state_id=state_id(row))
            yield row
        action = event["action"]
        actions[action] += 1
        if action in ("double_pass", "beaver_pass"):
            assert legal_offer and index == len(turns)-1 and "dice" not in event
            assert (g["winner"],g["points"]) == ((seat,cube) if action=="double_pass" else (3-seat,2*cube))
            return
        if action in ("double_take", "beaver_take"):
            assert legal_offer
            cube *= 2 if action == "double_take" else 4
            holder = 3-seat
        else:
            assert action == ("opening" if not index else "no_double" if legal_offer else "opponent_owns_cube")
        assert event["checker_stake"] == cube and event["checker_owner"] == owner_for(seat,holder)
        dice = sorted([a,b],reverse=True) if not index else [rng.randint(1,6),rng.randint(1,6)]
        legal = possible_moves(board,*dice) or [board]
        post = event["post"]
        assert event["dice"] == dice and post in legal
        assert event["forced"] == (len(legal)==1) and event["dance"] == (post==board)
        outcome = native.check_game_over(post)
        if outcome:
            assert index == len(turns)-1 and outcome == event["terminal_multiplier"] > 0
            assert (g["winner"],g["points"]) == (seat,cube*(outcome if holder else 1))
            return
        seat, board = 3-seat, native.flip_board(post)
    raise AssertionError(f"Unsettled source game {group}")


def freeze_split(root, split):
    panel = PANELS[split]
    out = root/split
    game_hashes, game_lengths, seeds = {}, {}, set()
    game_files = []
    for number in range(1,panel.game_count+1):
        path = out/"games"/f"{number:04d}.json"
        g = json.loads(path.read_bytes())
        assert g["game"] == number and g["seed"] not in seeds
        seeds.add(g["seed"])
        group = f"{panel.name}/{number:03d}"
        game_lengths[group] = len(g["turns"])-1
        game_files.append((path,group))
        game_hashes[path.name] = sha(path)
    frame_count = sum(game_lengths.values())
    prob = panel.draw_size/frame_count
    router = OnePlyRouter()
    actions, frame_owners, draw_owners, networks = Counter(), Counter(), Counter(), Counter()
    pool = []
    # The heap retains only the smallest ranks across all eligible visits.
    def frame():
        for path,group in game_files:
            g = json.loads(path.read_bytes())
            for row in replay(g,panel,group,router,prob,actions):
                frame_owners[row["owner"]] += 1
                rank = int.from_bytes(digest_key([panel.draw_key,row["id"]]), "big")
                entry = (-rank, row["id"], row)
                if len(pool)<panel.draw_size:
                    heapq.heappush(pool,entry)
                elif rank < -pool[0][0]:
                    heapq.heapreplace(pool,entry)
                yield row
    write_lines(out/"frame.jsonl",frame())
    draw = [r for _,_,r in sorted(pool, key=lambda entry:-entry[0])]
    assert sum(frame_owners.values()) == frame_count and len(draw)==panel.draw_size
    write_lines(out/"draw.jsonl",draw)
    for row in draw:
        draw_owners[row["owner"]] += 1
        networks[row["network"]] += 1
    manifest = dict(outputs={p:sha(out/p) for p in ("frame.jsonl","draw.jsonl")},
                    game_generator_sha256=sha(Path(__file__).with_name("replication_games.py")),
                    game_launcher_sha256=sha(Path(__file__).with_name("large_games.py")), sampler_sha256=sha(Path(__file__)),
                    sampling_plan_sha256=sha(root/"sampling_plan.json"), source_games=game_hashes,
                    eligible_turns_by_game=game_lengths, frame=frame_count, draw=len(draw),
                    source_game_count=len(game_files), sample_games=len({r["group"] for r in draw}),
                    distinct_states=len({r["sampling_state_id"] for r in draw}), actions=dict(actions),
                    frame_owners=dict(frame_owners), draw_owners=dict(draw_owners), networks=dict(networks),
                    race_count=sum(bool(native.is_race(r["board"])) for r in draw),
                    replay_verified_games=len(game_files), replay_verified_eligible_turns=frame_count)
    write_frozen(out/"manifest.json", manifest)
    print(split,frame_count,len(draw),manifest["outputs"],flush=True)


def combine(root):
    rows, seeds, seen_ids = [], set(), set()
    draw_states, manifests = {}, {}
    historical_states, historical_seeds = set(), set()
    for prior in ("preroll","replication","confirmation"):
        prior_dir = REPO/f"logs/cube_vig_population_{prior}"
        with (prior_dir/"frame.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                historical_seeds.add(json.loads(line)["seed"])
        with (prior_dir/"draw.jsonl").open(encoding="utf-8") as stream:
            historical_states.update(json.loads(line)["sampling_state_id"] for line in stream)
    for split,panel in PANELS.items():
        out = root/split
        manifest = json.loads((out/"manifest.json").read_bytes())
        assert all(sha(out/k)==v for k,v in manifest["outputs"].items())
        prior_seeds = {int.from_bytes(digest_key([panel.game_key,panel.dice_seed,n])[:8],"big")
                       for n in range(1,panel.game_count+1)}
        assert len(prior_seeds)==panel.game_count and not (seeds|historical_seeds)&prior_seeds
        seeds.update(prior_seeds)
        split_draw = [json.loads(s) for s in (out/"draw.jsonl").read_text(encoding="utf-8").splitlines()]
        assert len(split_draw)==panel.draw_size and all(r["split"]==split for r in split_draw)
        ids = {r["id"] for r in split_draw}
        assert len(ids)==len(split_draw) and not seen_ids&ids
        seen_ids.update(ids)
        draw_states[split] = Counter(r["sampling_state_id"] for r in split_draw)
        rows.extend(split_draw)
        manifests[split] = sha(out/"manifest.json")
    write_lines(root/"draw.jsonl",rows)
    overlaps = {split:{other:sum(n for k,n in counts.items() if k in draw_states[other])
                       for other in PANELS if other!=split} for split,counts in draw_states.items()}
    write_frozen(root/"manifest.json",dict(outputs={"draw.jsonl":sha(root/"draw.jsonl")},
                 split_manifests_sha256=manifests, sampling_plan_sha256=sha(root/"sampling_plan.json"),
                 rows=len(rows), games=len(seeds), shared_game_seeds=0,
                 natural_state_occurrences_in_other_splits=overlaps,
                 occurrences_matching_an_earlier_draw={s:sum(n for k,n in c.items() if k in historical_states)
                                                       for s,c in draw_states.items()}))
    print("Combined:", len(rows),"turns across",len(seeds),"disjoint games", flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split",choices=(*PANELS,"combine"))
    cli.add_argument("--out",type=Path,default=OUT)
    args=cli.parse_args()
    if args.split=="combine":
        combine(args.out)
    else:
        freeze_split(args.out,args.split)
