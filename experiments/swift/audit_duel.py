"""Audit the completed 3T head-to-head aggregate using only Python's standard library."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from math import fsum, isclose, sqrt
from pathlib import Path
from random import Random
from statistics import NormalDist, covariance, variance

HERE = Path(__file__).resolve().parent
ROOT = HERE/"local/duel"


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def read_game(i):
    raw = (ROOT/"games"/f"{i}.json").read_bytes()
    record = json.loads(raw)
    require(record["level"]=="truncated3" and record["threads"]==4,i)
    game, = record["games"]
    dice = Random(game["seed"])
    while True:
        left,right = (dice.randrange(1,7) for _ in range(2))
        if left!=right:
            break
    side = 1 if left>right else 2
    require(game["start_player"]==side,i)
    plays = game["rolls"]
    require(0<plays<=1000,i)
    for p,(n,cube_calls) in enumerate(game["calls"],1):
        require(n==(plays+int(p==side))//2 and 0<=cube_calls<=plays,i)
    cube = game["cube_at_end"]
    require(cube in [2**x for x in range(11)],i)
    award = {"single":1,"gammon":2,"backgammon":3}[game["win_type"]]
    if game["termination"]=="pass":
        require(award==1 and game["winner"]==(side if plays%2==0 else 3-side),i)
    else:
        require(game["termination"]=="bearoff" and (cube>1 or award==1),i)
    raw_points = cube*award*{1:1,2:-1}[game["winner"]]
    require(raw_points==game["raw_points"] and isclose(raw_points-game["luck_points"],
            game["adjusted_points"],abs_tol=1e-12),i)
    return game,hashlib.sha256(raw).digest()


def main():
    data = json.loads((ROOT/"results.json").read_text())
    spec = json.loads((ROOT/"plan.json").read_text())
    require(spec==data["settings"] and spec["games"]==50000 and spec["beta"]==1,spec)
    require(hashlib.sha256((ROOT/"duel.zip").read_bytes()).hexdigest()==spec["sha256"],"bundle")
    with ThreadPoolExecutor(8) as pool:
        records,hashes = zip(*pool.map(read_game,range(50000)))
    plan = [(g["seed"],g["start_player"]) for g in records]
    require(len({s for s,_ in plan})==50000 and
            hashlib.sha256(json.dumps(plan).encode()).hexdigest()==spec["schedule_sha256"],"seeds")
    sides = [[g for g in records if g["start_player"]==s] for s in [1,2]]
    require([len(side) for side in sides]==[25000,25000],"openers")
    require(sum(g["winner"]==1 for g in records)==data["Swift_wins"],"wins")
    require(sum(g["raw_points"] for g in records)==data["net_points"],"net")
    require(Counter(g["termination"] for g in records)==data["terminations"],"termination")
    require(Counter(str(g["cube_at_end"]) for g in records)==data["cube"],"cube")
    require(sum(g["rolls"] for g in records)==data["rolls"],"rolls")
    scale = NormalDist().inv_cdf(.975)
    for label in ("raw","luck","adjusted"):
        key = label+"_points"
        avg = fsum(g[key] for g in records)/50000
        var = 0
        for side in sides:
            y = [g["raw_points"] for g in side]
            luck = [g["luck_points"] for g in side]
            var += {"raw":variance(y),"luck":variance(luck),
                "adjusted":variance(y)+variance(luck)-2*covariance(y,luck)}[label]/100000
        se = sqrt(var)
        saved = data["stats"][label]
        require(all(isclose(x,y,abs_tol=1e-11) for x,y in zip(
            [avg,se,avg-scale*se,avg+scale*se],
            [saved["mean_ppg"],saved["se_ppg"],*saved["ci95_ppg"]],strict=True)),label)
    require(spec["policy"] == ["Swift", "S13"], "policy order")
    data["stage14_wins"] = data.pop("Swift_wins")
    data["by_opener"] = [dict(n=len(side),opener=p,
        adjusted_ppg=fsum(g["adjusted_points"] for g in side)/len(side),
        stage14_wins=sum(g["winner"]==1 for g in side)) for p,side in zip(["Stage 14","S13"],sides)]
    data["ordered_receipt_digest"] = hashlib.sha256(b"".join(hashes)).hexdigest()
    (HERE/"duel_results.json").write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")
    print(json.dumps(data,indent=2))


if __name__=="__main__":
    main()
