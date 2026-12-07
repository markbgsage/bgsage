"""Paired pure-race diagnostic with saved fits and board-valid 1P inputs."""
import argparse
import gzip
import json
from pathlib import Path
import pickle

import numpy as np
from threadpoolctl import threadpool_limits

from benchmark import DEFAULT_RUN, dump, sha
from features import build_features, native
import jump_model


def run_study(run):
    fixed = json.loads((run / "fit.json").read_text())["artifacts"]
    assert all(sha(run / name) == value for name, value in fixed.items())
    with gzip.open(run / "benchmark.jsonl.gz", "rt", encoding="utf-8") as stream:
        rows = [row for line in stream if native.is_race((row := json.loads(line))["board"])]
    with (run / "models.pkl").open("rb") as stream:
        models = pickle.load(stream)
    jump = json.loads((run / "jump.json").read_text())
    frozen = {r["id"]: r for line in (run / "test_predictions.jsonl").read_text().splitlines()
              if (r := json.loads(line))}
    weights = np.array([frozen[r["id"]]["weight"] for r in rows])
    cf_ref = np.array([r["target_cf"] for r in rows])
    cl_ref = np.array([r["target_cl"] for r in rows])
    vig_ref = cf_ref - cl_ref
    raw = build_features(rows)
    bounded = build_features(rows, bound_probabilities=True)
    affected = np.any(np.abs(bounded["probs"] - raw["probs"]) > 1e-7, axis=1)
    result = {"rows":len(rows), "roots":len({r["root_id"] for r in rows}),
              "changed_input_rows_1e_7":int(affected.sum()), "models":{}}
    index = next(i for i, r in enumerate(rows) if r["id"].endswith("/c82b2b8bde62b5cd"))
    result["example"] = {"id":rows[index]["id"], "rollout_cf":cf_ref[index],
        "rollout_cl":cl_ref[index], "owner":rows[index]["owner"]}
    sampling = lambda x: float(np.sqrt(np.average(x*x, weights=weights)))
    for phase, f in (("original", raw), ("bounded", bounded)):
        cl = f["cubeless"]
        candidates = {"janowski": f["baseline"], "janowski_final_clip": np.clip(f["baseline"],
                      f["hard_lower"],f["hard_upper"]), "jump": jump_model.predict(rows, f, jump)}
        candidates.update({m: model.predict(rows, f) for m, model in models.items()})
        x = np.clip(models["learned_life"].model.predict(f["small"]), 0, 1)
        candidates["learned_before_final_clip"] = f["dead"] + x * (f["live"] - f["dead"])
        result["models"][phase] = {name: {"vig_rmse":sampling((cf - cl) - vig_ref),
                                          "cf_rmse":sampling(cf - cf_ref)}
                                   for name,cf in candidates.items()}
        result[phase+"_cl_rmse"] = sampling(cl - cl_ref)
        result["example"][phase] = {"p":f["probs"][index], "cl":cl[index],
                "janowski_cf":f["baseline"][index], "learned_cf":candidates["learned_life"][index]}
        if phase == "original":
            for name in ("janowski", "learned_life", "board_net", "analogue", "jump"):
                expected = [frozen[r["id"]]["vig"][name] for r in rows]
                assert np.max(np.abs(candidates[name] - cl - expected)) < 3e-6
    for i,r in enumerate(rows):
        b = r["board"]
        p,gw,bw,gl,bl = bounded["probs"][i]
        assert 0 <= bw <= gw <= p <= 1 and 0 <= bl <= gl <= 1-p
        if max(b[19:25]) <= 0:
            assert bl == 0
        if min(b[1:7]) >= 0:
            assert bw == 0
        if sum(max(v,0) for v in b[1:25]) < 15:
            assert gl == bl == 0
        if sum(max(-v,0) for v in b[1:25]) < 15:
            assert gw == bw == 0
    dump(run/"bounded_races.json",result)
    print((run/"bounded_races.json").read_text())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    with threadpool_limits(limits=3):
        run_study(parser.parse_args().run)

