"""Generate a fixed S11R2 2P self-play panel and freeze its label-blind pre-roll sample."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random

REPO = Path(__file__).resolve().parents[2]
os.environ.setdefault("BGSAGE_BUILD_DIR",str(REPO/"build"))
from features import native, BgBotAnalyzer
from bgsage import STARTING_BOARD, possible_moves
from bgsage.weights import default_weights, bearoff_db_path
from network_routes import OnePlyRouter
from preroll_population import sha, state_id, write_lines

OUT = REPO/"logs/cube_vig_population_replication"
@dataclass(frozen=True)
class Panel:
    name: str
    game_count: int
    draw_size: int
    dice_seed: int
    label_seed: int
    draw_key: str

    @property
    def game_key(self):
        return f"{self.name}-game-v1"


PANELS = {
    "replication": Panel("replication", 128, 96, 3657291031, 2449676819, "replication-draw-v1"),
    "confirmation": Panel("confirmation", 512, 384, 1794292371, 428723151, "confirmation-turn-draw-v1"),
}
ARCHIVED_REPLICATION_GENERATOR = "77d1c3310b7adfcef129e9282531bb1f3997b4821d0851e6500ca968466bbf0c"


def digest_key(values):
    return hashlib.sha256(json.dumps(values, separators=(",",":")).encode()).digest()


def owner_for(seat, holder):
    return "centered" if holder == 0 else ("player" if holder == seat else "opponent")


def game(number, analyzer, panel):
    seed = int.from_bytes(digest_key([panel.game_key,panel.dice_seed,number])[:8],"big")
    rng = random.Random(seed)
    board = list(STARTING_BOARD)
    opening = []
    while True:
        a,b = rng.randint(1,6),rng.randint(1,6)
        opening.append([a,b])
        if a != b:
            break
    seat = 1 if a>b else 2
    cube,holder,turn = 1,0,0
    history = []
    while True:
        owner = owner_for(seat,holder)
        row = dict(turn=turn,player=seat,board=board,owner=owner,cube_value=cube,
                   can_offer=bool(turn and owner!="opponent"))
        history.append(row)
        if row["can_offer"]:
            cr = analyzer.cube_action(board,cube,owner,jacoby=True,beaver=True)
            if cr.should_double:
                if not cr.should_take:
                    row["action"] = "double_pass"
                    winner,points = seat,cube
                    break
                if cr.is_beaver:
                    if cr.equity_dt < -2.0:
                        row["action"] = "beaver_pass"
                        winner,points = 3-seat,2*cube
                        break
                    row["action"] = "beaver_take"
                    cube *= 4
                else:
                    row["action"] = "double_take"
                    cube *= 2
                holder = 3-seat
            else:
                row["action"] = "no_double"
        else:
            row["action"] = "opening" if turn==0 else "opponent_owns_cube"
        dice = [max(a,b),min(a,b)] if not turn else [rng.randint(1,6),rng.randint(1,6)]
        own = owner_for(seat,holder)
        moves = analyzer.checker_play(board,*dice,cube_value=cube,cube_owner=own,jacoby=True,beaver=True).moves
        legal = possible_moves(board,*dice) or [board]
        if moves:
            post = list(moves[0].board)
            assert post in legal
        else:
            assert legal == [board]
            post = board
        row.update(dice=dice,post=post,forced=len(legal)==1,dance=post==board,
                   checker_stake=cube,checker_owner=own)
        terminal = native.check_game_over(post)
        if terminal:
            assert terminal > 0
            row["terminal_multiplier"] = terminal
            winner,points = seat,cube*(1 if not holder else terminal)
            break
        board = native.flip_board(post)
        seat = 3-seat
        turn += 1
    return dict(game=number,seed=seed,opening=opening,winner=winner,points=points,turns=history)


def write_json(path,value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value,separators=(",",":"),allow_nan=False)+"\n",encoding="utf-8")
    tmp.replace(path)


def run(out,threads,panel):
    games_dir=out/"games"
    games_dir.mkdir(parents=True,exist_ok=True)
    cfg=default_weights()
    protocol=dict(model="S11R2",eval_level="2ply",jacoby=True,beaver=True,max_cube_value=0,
                  game_master_seed=panel.dice_seed,label_master_seed=panel.label_seed,game_count=panel.game_count,
                  native_sha256=sha(Path(native.__file__)),weights={Path(p).name:sha(Path(p)) for p in cfg.weight_paths_list},
                  bearoff_sha256=sha(Path(bearoff_db_path())),generator_sha256=sha(Path(__file__)),
                  draw_rule=f"Lowest SHA256 over ['{panel.draw_key}', id] before labeling; without replacement")
    proto=out/"protocol.json"
    if panel.name != "replication":
        protocol.update(draw_key=panel.draw_key, game_seed_key=panel.game_key, group_prefix=panel.name,
                        draw_size=panel.draw_size, label_batches=4, label_trials_per_batch=144)
    if proto.exists() and panel.name == "replication":
        old = json.loads(proto.read_bytes())
        if old.get("generator_sha256") == ARCHIVED_REPLICATION_GENERATOR:
            if {**protocol, "generator_sha256": ARCHIVED_REPLICATION_GENERATOR} != old:
                raise ValueError("Original replication policy or sampling specification changed")
            m = json.loads((out/"manifest.json").read_bytes())
            files = {**{out/k:v for k,v in m["outputs"].items()},
                     **{games_dir/k:v for k,v in m["source_games"].items()}}
            if (len(m["source_games"]) != panel.game_count or m["draw"] != panel.draw_size
                    or any(sha(k) != v for k,v in files.items())):
                raise ValueError("A frozen original replication artifact has changed")
            print("Verified complete original replication using its pinned generator hash", flush=True)
            return
    if proto.exists() and json.loads(proto.read_bytes())!=protocol:
        raise ValueError(f"Different generator or policy in {out}")
    write_json(proto,protocol)
    analyzer=BgBotAnalyzer(eval_level="2ply",cubeful=True,parallel_threads=threads)
    router=OnePlyRouter()
    frame=[];source_hashes={};outcomes=Counter();actions=Counter()
    for n in range(1,panel.game_count+1):
        path=games_dir/f"{n:03d}.json"
        if path.exists():
            g=json.loads(path.read_bytes())
        else:
            g=game(n,analyzer,panel);write_json(path,g)
        source_hashes[path.name]=sha(path);assert g["game"]==n
        group=f"{panel.name}/{n:03d}";hist=g["turns"]
        assert hist[0]["action"]=="opening" and len(set(hist[0]["dice"]))==2
        outcomes[g["points"]]+=1
        for t,r in enumerate(hist):
            actions[r["action"]]+=1
            if not t:continue
            prior=hist[t-1];assert r["board"]==native.flip_board(prior["post"])
            assert r["turn"]==t and r["player"]==3-prior["player"]
            rid=f"{group}/turn/{t}/cube"
            row=dict(id=rid,root_id=rid,group=group,cluster=group,seed=g["seed"],turn=t,player=r["player"],split="test",
                     source=f"{panel.name}_s11r2_2p",away1=0,away2=0,is_crawford=False,jacoby=True,beaver=True,
                     perspective="pre_roll",kind="cube",board=r["board"],parent_board=None,owner=r["owner"],
                     cube_value=r["cube_value"],can_offer=r["can_offer"],action=r["action"],eligible_turns_in_game=len(hist)-1,
                     predecessor=dict(id=f"{group}/turn/{t-1}/checker",parent_board=prior["board"],dice=prior["dice"],
                                      forced=prior["forced"],dance=prior["dance"]))
            slot=router.slot(row);route,network,_=router.names[slot]
            row.update(route=route,network=network,route_slot=int(slot),sampling_state_id=state_id(row))
            frame.append(row)
        if n % 8 == 0:
            print(f"{n}/{panel.game_count} games; {len(frame)} eligible turns",flush=True)
    for r in frame:
        r["inclusion_probability"]=panel.draw_size/len(frame);r["inverse_probability_weight"]=len(frame)/panel.draw_size
    draw=sorted(frame,key=lambda r:digest_key([panel.draw_key,r["id"]]))[:panel.draw_size]
    write_lines(out/"frame.jsonl",frame);write_lines(out/"draw.jsonl",draw)
    m=dict(protocol=protocol,outputs={n:sha(out/n) for n in ["frame.jsonl","draw.jsonl"]},
           source_games=source_hashes,frame=len(frame),draw=len(draw),sample_games=len({r["group"] for r in draw}),
           distinct_states=len({r["sampling_state_id"] for r in draw}),
           actions=actions,game_points=outcomes,frame_owners=Counter(r["owner"] for r in frame),
           draw_owners=Counter(r["owner"] for r in draw),networks=Counter(r["network"] for r in draw))
    write_json(out/"manifest.json",m)
    print(json.dumps({k:m[k] for k in ["outputs","frame","draw","sample_games","distinct_states","actions"]}),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path);p.add_argument("--threads",type=int,default=2)
    p.add_argument("--panel",choices=list(PANELS),default="replication")
    a=p.parse_args()
    run(a.out or REPO/f"logs/cube_vig_population_{a.panel}",a.threads,PANELS[a.panel])

