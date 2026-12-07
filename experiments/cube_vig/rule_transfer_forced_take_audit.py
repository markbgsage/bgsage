"""Compare independently played forced take paths with the standard fused ND/DT rollout."""
import hashlib
import json
import os
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
RUN = REPO / "logs/cube_vig_rule_transfer"
sys.path[:0] = [os.environ.get("BGSAGE_BUILD_DIR", str(REPO/"build")), str(REPO/"python")]
import bgbot_cpp as native
from bgsage.weights import WeightConfig, bearoff_db_path

def run():
    with (RUN/"aws/cloud_plan.jsonl").open(encoding="utf8") as stream:
        jobs = [j for line in stream if (j:=json.loads(line))["rep"] == 0 and j["away1"] and j["can_offer"]]
    # Panel chosen deterministically from the frozen legal offers in each scenario,
    # without looking at any prediction or rollout result.
    picked = []
    for scenario in sorted({r["scenario"] for r in jobs}):
        bases = [j for j in jobs if j["scenario"] == scenario]
        picked.extend(sorted(bases, key=lambda j:hashlib.sha256(("forced-take-audit/"+j["state"]).encode()).digest())[:32])
    protocol_path = REPO/"logs/cube_vig_population_large/validation/labels/manifest.json"
    spec = json.loads(protocol_path.read_bytes())
    config = dict(spec["protocol"]["config"],n_threads=8)
    weights=WeightConfig.from_model("stage11r")
    db=native.BearoffDB()
    assert db.load(bearoff_db_path())
    engine=native.create_rollout(weights.strategy_type,weights.weight_paths_list,weights.hidden_sizes_list,**config,
                                 **{k:native.TrialEvalConfig(ply=2) for k in ("checker","checker_late","cube","cube_late")})
    native.rollout_set_bearoff_db(engine,db)
    output = RUN/"native/forced_take_audit.jsonl"
    done={r["scenario"]+r["state"] for r in (json.loads(l) for l in output.read_text().splitlines())} if output.exists() else set()
    with output.open("a",encoding="utf8") as out:
        for j in picked:
            if j["scenario"]+j["state"] in done:continue
            a,b,c,s,board = (j[k] for k in ("away1","away2","cube_value","seed","board"))
            owner = native.CubeOwner.CENTERED if j["owner"] == "centered" else native.CubeOwner.PLAYER
            engine.set_seed(s)
            fused = engine.cube_decision(board,c,owner,a,b,False)
            engine.set_seed(s)
            take = engine.audit_live_branch(board,c*2,native.CubeOwner.OPPONENT,a,b)
            separate=native.mwc2eq(take.equity,a,b,c,False)
            engine.set_seed(s)
            ndonly=engine.audit_live_branch(board,c,owner,a,b)
            separate_nd=native.mwc2eq(ndonly.equity,a,b,c,False)
            nd,dp=fused["equity_nd"],fused["equity_dp"]
            out.write(json.dumps(dict(scenario=j["scenario"],state=j["state"],rep=0,seed=s,
                                      fused_dt=fused["equity_dt"],separate_dt=separate,nd=nd,dp=dp,
                                      separate_nd=separate_nd,fused_opt=fused["optimal_equity"],
                                      separate_opt=max(separate_nd,min(dp,separate))))+"\n")
            out.flush()
            done.add(j["scenario"]+j["state"])

if __name__=="__main__":
    run()
