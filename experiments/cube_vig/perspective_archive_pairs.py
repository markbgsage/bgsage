"""Cross-check the two historical rollout entry points at identical unlimited positions."""
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from benchmark import DEFAULT_RUN, dump, sha


def key(board, owner, cube):
    return tuple(board), owner, cube


def summary(rows):
    out = {"paired_checker_rows": len(rows), "distinct_next_roller_states": len({r["cube_id"] for r in rows})}
    # Each matched physical cube state has total weight one, including when
    # several previous checker candidates reached it from different boards.
    by_state = defaultdict(list)
    for r in rows:
        by_state[r["cube_id"]].append(r)
    for field in ("optimal", "forced_nd", "wrong_sign", "cubeless"):
        e = np.array([np.mean([r[field] for r in group]) for group in by_state.values()])
        if len(e):
            out[field] = {"mean":float(np.mean(e)), "mean_absolute":float(np.abs(e).mean()),
                          "rmse":float(np.sqrt(np.mean(e**2))), "max_absolute":float(np.abs(e).max())}
    return out


def main():
    path = Path(__file__).resolve().parents[2] / "data/money_benchmark/benchmark.json.gz"
    with gzip.open(path,"rt",encoding="utf-8") as stream:
        decisions = json.load(stream)["decisions"]
    cubes = {key(r["board"], r["cube_owner"], r["cube_value"]):r for r in decisions
             if r["kind"] == "cube" and r["tier"] == "rollout" and r["eval_level"] == "Rollout"}
    opposite = {"player":"opponent","opponent":"player","centered":"centered"}
    pairs = []
    for r in decisions:
        if r["tier"] != "rollout" or r["kind"] != "checker":
            continue
        for move in r["moves"]:
            if move["eval_level"] != "Rollout":
                continue
            b = move["board"]
            flipped = [b[25], *(-n for n in b[24:0:-1]), b[0]]
            c = cubes.get(key(flipped, opposite[r["cube_owner"]], r["cube_value"]))
            if c is None:
                continue
            nd = c["equity_nd"]
            taking = min(c["equity_dt"],c["equity_dp"])
            optimal = max(nd,taking) if c["cube_owner"] != "opponent" else nd
            p,gw,bw,gl,bl = c["probs"]
            cl = 2*p - 1 + gw + bw - gl - bl
            cf = move["equity"]
            pairs.append({"cube_id":c["key"], "checker_id":r["key"], "cube_gain":optimal-nd,
                          "optimal":cf+optimal, "forced_nd":cf+nd, "wrong_sign":cf-optimal,
                          "cubeless":move["cubeless_equity"]+cl})
    result={"source":str(path.name), "sha256":sha(path), "all":summary(pairs),
            "double_worth_more_than_0.005":summary([r for r in pairs if r["cube_gain"]>.005]),
            "pairs":pairs}
    dump(DEFAULT_RUN/"perspective_archive_pairs.json",result)
    print(json.dumps({k:v for k,v in result.items() if k!="pairs"},indent=2))


if __name__=="__main__":
    main()
