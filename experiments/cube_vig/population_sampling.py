"""Freeze the unweighted census and a label-blind draw of played unlimited positions.

Run from any directory: python population_sampling.py. Source matches have
filtered analytic records, but complete dice, played moves and cube actions in
the original text. Use native move legality and actual chosen-board records
to recover every checker turn, including dances; never use rollout selection.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re

from features import REPO, native
from network_routes import OnePlyRouter
from bgsage import STARTING_BOARD, possible_moves

ARCHIVE = REPO / "data" / "money_benchmark"
OUTPUT = REPO / "logs" / "cube_vig_population"
PARTITIONS = {"train": 640, "validation": 192, "test": 320}
DRAW_PREFIX = b"cube-vig-natural-occurrences-v1\0"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def actions(text):
    header = next(line for line in text.splitlines() if line.startswith(" Sage : 0"))
    width = header.rindex("Sage : 0") - 1
    for line in text.splitlines():
        if re.match(r"^\s*\d+\) ", line):
            assert line[3:5] == ") "
            for player, payload in enumerate((line[5:5+width], line[5+width:]), 1):
                if payload.strip():
                    yield player, payload.strip()


def counts(board):
    """Mover checker counts on points 1..25, ignoring off and the opponent."""
    return [max(n, 0) for n in board[1:]]


def move_signature(board, notation):
    result = counts(board)
    for token in notation.split():
        points = [int(p) for p in token.split("/")]
        result[points[0]-1] -= 1
        if points[-1]:
            result[points[-1]-1] += 1
    return result


def read_game(seed, split, router, audit, paths):
    group = f"standard/{seed}"
    rng = random.Random(seed)
    txt = ARCHIVE / "xg" / f"seed_{seed}.txt"
    original = ARCHIVE / "build" / "stage1" / f"seed_{seed}.json"
    paths.update((txt, original))
    text = txt.read_text(encoding="utf-8-sig")
    events = list(actions(text))
    opener = [rng.randint(1, 6), rng.randint(1, 6)]
    first_roll = next(item for _,item in events if re.match(r"[1-6]{2}:", item))
    assert list(map(int, first_roll[:2])) == opener
    if not re.match(r"[1-6]{2}:", events[0][1]) or opener[0] == opener[1]:
        return None, ("opening_cube_action" if ":" not in events[0][1] else "opening_doublet")
    rng = random.Random(seed)
    decisions = json.loads(original.read_bytes())["decisions"]
    by_turn = {(d["turn"],d["kind"]): d for d in decisions}
    board = list(STARTING_BOARD)
    owner_seat, cube, turn, idx = 0, 1, 0, 0
    checkers, cubes = [], []
    game_over = 0
    consumed = set()

    def relative(seat):
        return "centered" if not owner_seat else ("player" if owner_seat == seat else "opponent")

    def add_route(row):
        slot = router.slot(row)
        route, net, _ = router.names[slot]
        row.update(route=route, network=net, route_slot=int(slot))

    while idx < len(events):
        player = turn % 2 + 1
        actor, item = events[idx]
        assert player == actor and not game_over, (seed, turn, actor, item)
        owner_before, cv_before = relative(player), cube
        base = dict(group=group, seed=seed, turn=turn, player=player, split=split,
                    source="standard_selfplay", away1=0, away2=0, is_crawford=False,
                    jacoby=True, beaver=True)
        cube_key = (turn,"cube")
        if cube_key in by_turn:
            d = by_turn[cube_key]
            assert (d["board"],d["cube_owner"],d["cube_value"],d["player"]) == (board,owner_before,cube,player)
            consumed.add(cube_key)
            audit["original_cube_states_verified"] += 1
        cube_available = bool(turn and owner_before != "opponent")
        action = "no_double" if cube_available else ("opening" if not turn else "opponent_owns_cube")
        if item.startswith("Doubles => "):
            assert cube_available and int(item.split()[-1]) == 2*cube
            idx += 1
            other, reply = events[idx]
            assert other == 3-player and reply in {"Takes","Drops"}
            action = "double_take" if reply == "Takes" else "double_pass"
            idx += 1
            if reply == "Takes":
                cube *= 2
                owner_seat = other
            else:
                game_over = 1
                assert idx == len(events)
                assert checkers
                checkers[-1]["followed_by_pass"] = True
        cid = f"{group}/turn/{turn}/cube"
        cr = dict(**base, id=cid, root_id=cid, perspective="pre_roll", kind="cube",
                  board=board, parent_board=None, owner=owner_before, cube_value=cv_before,
                  can_offer=cube_available, action=action)
        add_route(cr)
        cubes.append(cr)
        if game_over:
            break
        actor, item = events[idx]
        assert actor == player and item[2] == ":"
        dice = list(map(int,item[:2]))
        assert dice == [rng.randint(1,6), rng.randint(1,6)]
        idx += 1
        legal = possible_moves(board, *dice)
        if not legal:
            legal = [board]
        target = move_signature(board,item[3:])
        matches = [b for b in legal if counts(b) == target]
        source_key = (turn,"checker")
        if source_key in by_turn:
            d = by_turn[source_key]
            assert (d["board"],d["cube_owner"],d["cube_value"],d["dice"],d["player"]) == (board,relative(player),cube,dice,player)
            post = d["moves"][0]["board"]
            assert post in matches, (seed,turn,"chosen move",board,item,post,len(matches))
            consumed.add(source_key)
            audit["original_chosen_boards_verified"] += 1
        elif len(matches) == 1:
            post = matches[0]
            audit["unique_text_and_legal_endpoint"] += 1
        else:
            next_anchor = by_turn.get((turn+1,"checker")) or by_turn.get((turn+1,"cube"))
            if next_anchor:
                post = native.flip_board(next_anchor["board"])
                assert post in matches, (seed,turn,"next anchor",item,len(matches))
                audit["ambiguous_text_resolved_by_next_original_state"] += 1
            else:
                raise ValueError((seed, turn, "nonunique reconstructed play", item, len(matches)))
        game_over = native.check_game_over(post)
        if game_over:
            assert game_over > 0 and idx == len(events)
            audit["terminal_checker_moves"] += 1
        else:
            rid = f"{group}/turn/{turn}/checker"
            row = dict(**base, id=rid, root_id=rid, perspective="post_move", kind="checker",
                       board=post,parent_board=board,owner=relative(player),cube_value=cube,
                       dice=dice,legal_count=len(legal),forced=len(legal)==1,dance=post==board,
                       followed_by_pass=False)
            add_route(row)
            checkers.append(row)
        board = native.flip_board(post)
        turn += 1
    assert game_over and set(by_turn) == consumed, (seed,game_over,set(by_turn)-consumed)
    # The historical source reports raw multipliers even when the cube never turned.
    # A win by passing gives the cube value immediately before the offer.
    winning_line = next(line for line in text.splitlines() if "Wins " in line)
    win_player = 1 if winning_line.index("Wins") < 20 else 2
    points = int(re.search(r"Wins (\d+) point",winning_line)[1])
    assert (win_player, points) == (player, cube * game_over), (seed,win_player,points,player,cube,game_over)
    return (checkers,cubes), None


def write_jsonl(path, rows):
    temp = path.with_suffix(".tmp")
    with temp.open("w",encoding="utf-8",newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row,separators=(",",":"))+"\n")
    temp.replace(path)


def state_key(row):
    return tuple(row["board"]), row["owner"], row["cube_value"]


def describe(rows):
    states = Counter(state_key(row) for row in rows)
    networks = Counter(row["network"] for row in rows)
    specialist = [row for row in rows if row["network"].startswith("bg_")]
    return {
        "occurrences": len(rows),
        "games": len({row["group"] for row in rows}),
        "distinct_board_states": len(states),
        "repeated_state_extra_occurrences": len(rows) - len(states),
        "forced": sum(row["forced"] for row in rows),
        "dance": sum(row["dance"] for row in rows),
        "followed_by_pass": sum(row["followed_by_pass"] for row in rows),
        "owner": dict(Counter(row["owner"] for row in rows)),
        "network": dict(sorted(networks.items())),
        "route": dict(sorted(Counter(row["route"] for row in rows).items())),
        "backgame_network_occurrences": len(specialist),
        "backgame_network_games": len({row["group"] for row in specialist}),
        "games_per_network": {
            name: len({row["group"] for row in rows if row["network"] == name})
            for name in sorted(networks)
        },
    }


def partition(rows, fold):
    return [row for row in rows if fold == "all" or row["split"] == fold]


def main(output):
    frozen = REPO / "logs" / "cube_vig"
    assignments_file = frozen / "dataset_manifest.json"
    split = json.loads(assignments_file.read_bytes())["assignments"]
    route_provenance = frozen / "features.provenance.json"
    reference = json.loads(route_provenance.read_bytes())
    assert digest(Path(native.__file__)) == reference["binary_sha256"]
    for path, expected in reference["inputs"].items():
        assert digest(REPO / path) == expected

    audit, excluded, paths = Counter(), {}, set()
    frame, cube_frame = [], []
    router = OnePlyRouter()
    for seed in range(1, 501):
        data, reason = read_game(seed, split[f"standard/{seed}"], router, audit, paths)
        if reason:
            excluded[seed] = reason
        else:
            checker, cube = data
            frame.extend(checker)
            cube_frame.extend(cube)
    draw = []
    for fold, n in PARTITIONS.items():
        pool = partition(frame, fold)
        assert len(pool) >= n
        pool.sort(key=lambda r: hashlib.sha256(DRAW_PREFIX + r["id"].encode()).digest())
        draw.extend(pool[:n])
    assert len({row["id"] for row in frame}) == len(frame)
    assert len({row["id"] for row in cube_frame}) == len(cube_frame)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("frame", frame), ("draw", draw), ("cube_frame", cube_frame)):
        write_jsonl(output / (name + ".jsonl"), rows)
    folds = ("all", *PARTITIONS)
    sources = {p.relative_to(REPO).as_posix(): digest(p) for p in sorted(paths)}
    (output / "source_hashes.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    train_states = {state_key(r) for r in partition(frame, "train")}
    manifest = {
        "policy": "Historical Sage cubeful 3P selfplay. Opening mover fixed; both seats identical. "
                  "The original generator (4a57390) selected the Stage 9 production default; "
                  "the archive does not pin the historical binary or weights. "
                  "Network labels here describe the later frozen S11R2 1P evaluator.",
        "selection": "Standard-start seeds 1..500; omit entire games with opening doublets "
                     "or opening offers; every played nonterminal checker endpoint contributes once.",
        "sample": "Per split, ascending SHA256 of UTF-8 cube-vig-natural-occurrences-v1 "
                  "followed by one NUL byte and the UTF-8 occurrence ID, without replacement. "
                  "Game assignments match the original benchmark.",
        "excluded_games": excluded,
        "excluded_reason_counts": dict(Counter(excluded.values())),
        "audit": dict(audit),
        "frame": {k: describe(partition(frame, k)) for k in folds},
        "draw": {k: describe(partition(draw, k)) for k in folds},
        "cube_frame": {
            k: dict(Counter(r["action"] for r in partition(cube_frame, k))) for k in folds
        },
        "overlap_with_train_frame_by_endpoint_stake_owner": {
            k: sum(state_key(r) in train_states for r in partition(frame, k))
            for k in ("validation", "test")
        },
        "sha256": {
            name: digest(output / name)
            for name in ("frame.jsonl", "draw.jsonl", "cube_frame.jsonl", "source_hashes.json")
        },
        "game_assignments_sha256": digest(assignments_file),
        "routing_inputs_manifest_sha256": digest(route_provenance),
        "route_script_sha256": digest(Path(__file__).with_name("network_routes.py")),
        "script_sha256": digest(Path(__file__)),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(dict(census=len(frame), draw=len(draw), excluded=len(excluded), audits=audit)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    main(parser.parse_args().output)
