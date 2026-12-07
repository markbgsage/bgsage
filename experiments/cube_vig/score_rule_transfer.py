"""Score the frozen S11 static and one-roll rule transfers on identical turns."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from population_large_score import bootstrap_rmse


HERE = Path(__file__).resolve().parent
RUN = HERE.parents[1] / "logs/cube_vig_rule_transfer"
DATA = HERE / "artifacts/cube_vig_population_bounded_refresh"
FORECAST = "8a5c163a1eb8f064ef2e11d227673991edfefe548271c4b6df3325e2aa2ac72e"
PLAN = "64d42af860cfe26480f2e230006023c9a5a22e304c96010f43b3c18fbf0da350"
SETTINGS = ("money_on", "money_off", "match_2_4", "match_5_3", "match_3_7")
MODELS = ("static", "roll21", "janowski", "janowski21")


def load_lines(path, checksum=None):
    raw = path.read_bytes()
    if checksum and hashlib.sha256(raw).hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch for {path}")
    if path.suffix == ".gz":
        raw = gzip.decompress(raw)
    return [json.loads(line) for line in raw.splitlines()]


def pooled(parts, legal):
    nd = float(np.mean([p["nd"] for p in parts]))
    cl = float(np.mean([p["cl"] for p in parts]))
    dt = float(np.mean([p["dt"] for p in parts])) if legal else None
    offer = legal and min(1., dt) > nd
    cf = min(1., dt) if offer else nd
    return dict(cf=cf, cl=cl, vig=cf-cl, nd=nd, dt=dt, double=offer)


def fresh_refs():
    jobs = load_lines(RUN/"aws/cloud_plan.jsonl", PLAN)
    raw = {}
    identity = None
    for i, start in enumerate(range(0, len(jobs), 16)):
        shard = json.loads((RUN/"aws/results"/f"{i:06}.json").read_bytes())
        if identity is None:
            identity = shard["identity"]
        elif identity != shard["identity"]:
            raise ValueError("Mixed rollout identities")
        for ref, j in zip(shard["rows"], jobs[start:start+16], strict=True):
            key = (j["state"], j["scenario"])
            p = ref["payload"]
            if (any(ref[k] != j[k] for k in ("state", "rep", "scenario", "split"))
                    or p["seed"] != j["seed"] or abs(p["dp"] - 1) > 2e-5
                    or p["dead"] and (abs(p["cl"]-p["nd"]) > 1e-8 or j["can_offer"])):
                raise ValueError(f"Invalid reference {key}/{j['rep']}")
            if j["rep"] in raw.setdefault(key, {}):
                raise ValueError(f"Repeated batch {key}/{j['rep']}")
            raw[key][j["rep"]] = (j["can_offer"], p)
    refs = {}
    for key, group in raw.items():
        legal, parts = zip(*(group[r] for r in range(4)))
        assert len(set(legal)) == 1 and len({p["dead"] for p in parts}) == 1
        ref = pooled(parts, legal[0])
        ref.update(dead=parts[0]["dead"], legal=legal[0], halves=[pooled(parts[k::2],legal[0])["vig"] for k in (0,1)])
        refs[key] = ref
    assert len(jobs) == 62512 and len(refs) == 3907*4
    return refs, identity


def original_ref(row):
    return dict(cf=row["target_cf"], cl=row["target_cl"], vig=row["target_vig"],
                nd=row["equity_nd"], dt=row["equity_dt"], double=row["root_action"] != "nd",
                legal=row["can_offer"], dead=False, halves=row["half_vigs"])


def rms(a):
    return float(np.sqrt(np.mean(a*a)))


def interval(errors, games, frame):
    dist = bootstrap_rmse(games, frame, errors[:, :2])
    return np.quantile(dist[:, 0]-dist[:, 1], [.025, .975]).tolist()


def score(rows, forecasts, refs, base_predictions):
    n = len(rows)
    games = [r["group"] for r in rows]
    frame = [f"large-test/{i:03d}" for i in range(1,1601)]
    pred = np.array([[p[m]["vig"] for m in MODELS] for p in forecasts])
    target = np.array([r["vig"] for r in refs])
    errors = pred - target[:, None]
    legal = np.array([r["legal"] for r in refs])
    live = np.array([not r["dead"] for r in refs])
    target_cf = np.array([r["cf"] for r in refs])
    target_cl = np.array([r["cl"] for r in refs])
    ref_offer = np.array([r["double"] for r in refs])
    ref_nd = np.array([r["nd"] for r in refs])
    ref_dt = np.array([r["dt"] if r["legal"] else np.nan for r in refs])
    gaps = np.abs(ref_nd - np.minimum(1., ref_dt))
    halves = np.array([r["halves"] for r in refs])
    delta_target = target-np.array([r["target_vig"] for r in rows])
    delta_errors = (pred-base_predictions)-delta_target[:,None]
    for f, r in zip(forecasts, refs, strict=True):
        if bool(f["nd_dead"]) != r["dead"] or bool(f["can_offer"]) != r["legal"]:
            raise ValueError(f"Reference/prediction rule mismatch at {f['id']}")
        for m in MODELS:
            if abs(f[m]["cf"] - f["cl_1p"] - f[m]["vig"]) > 2e-6:
                raise ValueError("Inconsistent vig")
        if r["dead"] and (abs(r["vig"]) > 2e-6 or max(abs(f[m]["vig"]) for m in MODELS) > 3e-6):
            raise ValueError(f"Nonzero dead cube vig at {f['id']}")
    models = {}
    for j, m in enumerate(MODELS):
        ff = [f[m] for f in forecasts]
        pf = np.array([p["cf"] for p in ff])
        calls = np.array([p["double"] for p in ff])
        models[m] = dict(vig_rmse=rms(errors[:,j]), vig_mae=float(np.mean(abs(errors[:,j]))),
                         bias=float(np.mean(errors[:,j])), cf_rmse=rms(pf-target_cf),
                         cf_nd_rmse=rms(np.array([p["nd"] for p in ff])-ref_nd),
                         cf_take_rmse=rms(np.array([p["dt"] for p in ff])[legal]-ref_dt[legal]),
                         rule_change_rmse=rms(delta_errors[:,j]), offers=int(calls[legal].sum()),
                         offer_disagreements=int((calls[legal] != ref_offer[legal]).sum()),
                         avg_offer_regret=float(np.sum(gaps[legal]*(calls[legal] != ref_offer[legal]))/n))
    groups = {}
    for label, mask in {"all":np.ones(n,dtype=bool), "cube_live":live,
                        "centered":np.array([r["owner"]=="centered" for r in rows]),
                        "turned":np.array([r["owner"]!="centered" for r in rows]),
                        "pure_race":np.array([r["race"] for r in forecasts])}.items():
        e = errors[mask]
        a,b = rms(e[:,0]),rms(e[:,1])
        groups[label] = dict(n=int(mask.sum()), static=a, roll21=b, improvement=a-b,
                             interval=interval(e,[g for g,keep in zip(games,mask) if keep],frame))
    return dict(n=n, distinct_games=len(set(games)), live=int(live.sum()), legal=int(legal.sum()),
                reference_offers=int(ref_offer[legal].sum()), models=models, groups=groups,
                cl_rmse=rms(np.array([f["cl_1p"] for f in forecasts])-target_cl),
                rollout_half_difference_rms=rms(halves[:,0]-halves[:,1]),
                half_reference_improvements=[rms(pred[:,0]-h)-rms(pred[:,1]-h) for h in halves.T])


def main():
    rows = load_lines(DATA/"test/benchmark.jsonl.gz")
    ff = load_lines(RUN/"predictions/test.jsonl", FORECAST)
    refs, identity = fresh_refs()
    by_rule = {s:[f for f in ff if f["scenario"]==s] for s in SETTINGS}
    base_predictions = np.array([[f[m]["vig"] for m in MODELS] for f in by_rule["money_on"]])
    out = dict(forecasts_sha256=FORECAST, plan_sha256=PLAN, reference_native_sha256=identity["engine_sha256"],
               seed=81861, bootstrap_games=1600, bootstrap_draws=10000, settings={})
    targets = []
    for s, f in by_rule.items():
        assert len(rows) == len(f) == 4000
        for r,p in zip(rows,f,strict=True):
            assert (r["id"],r["group"],r["sampling_state_id"]) == (p["id"],p["group"],p["state"])
        rs = [original_ref(r) if s=="money_on" else refs[r["state_key"],s] for r in rows]
        out["settings"][s] = score(rows, f, rs, base_predictions)
        targets.extend(dict(id=r["id"],scenario=s,state=r["state_key"],**v) for r,v in zip(rows,rs,strict=True))
    (RUN/"scores.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    packed = "\n".join(json.dumps(v,separators=(",",":"),allow_nan=False) for v in targets)+"\n"
    (RUN/"test_references.jsonl.gz").write_bytes(gzip.compress(packed.encode(),mtime=0))
    print(json.dumps({s:v["groups"]["all"] for s,v in out["settings"].items()},indent=2))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
