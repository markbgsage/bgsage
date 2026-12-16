"""Build a compact ledger and verify independently replayed scores and model hashes."""
import hashlib
import json
from prepare import HERE,LOCAL


def read(stem):
    return json.loads((LOCAL / (stem+".json")).read_text())


def run():
    out = dict(engine="0c4b3be3963ae26713b4943a6608b97fbfbfe8b4",
               audit=read("fresh_audit"),probe=read("strategic_probe"),teacher=read("depth"),
               rollout=read("rollout_check"),coverage=read("coverage"),forecast=read("forecast_probe"))
    compact,swing=read("compact_scores"),read("swing_scores")
    swing.update(read("swing_forecast_scores"))
    primary = read("native_replay")
    fast = read("gated_replay")
    trigger = read("trigger")
    out["trigger"] = {k:trigger[k] for k in ("cutoff","dev_n","dev_switches")}
    out["scores"] = {}
    other = [read(s) for s in ("whole_game","compare_scores","tactical_scores","margin_scores")]
    for name in primary:
        group = out["scores"][name] = {}
        for tag in ("s13","paired","compact_joint","gated"):
            group[tag] = (fast if tag=="gated" else primary)[name][tag]
        for tag,ref in (("compact_joint",compact["joint"][name]),("gated",trigger[name])):
            assert abs(group[tag]["pr"]-ref["pr"])<1.e-10
            group[tag]["changed"] = ref["changed"]
        group["gated"].update({k:trigger[name][k] for k in ("boards","previous","changed_vs_full")})
        for tag,row in {**compact,**swing}.items():
            if tag=="joint":
                continue
            row = row[name]
            item = {k:row[k] for k in ("pr","ci_s13","changed","ci_direct","delta_direct") if k in row}
            group["compact_"+tag] = item
        for source,label in zip(other,("native","compare","offline","margin")):
            for tag,row in source.get(name,{}).items():
                if tag in ("paired","s13"):
                    continue
                group[label+"_"+tag] = {k:row[k] for k in ("pr","ci_s13","cube")}
    out["models"] = {}
    for tag,item in {**compact,**swing}.items():
        path = LOCAL / f"compact_{tag}.bin"
        assert hashlib.sha256(path.read_bytes()).hexdigest()==item["sha256"]
        out["models"][path.name] = item["sha256"]
    base = LOCAL / "native_paired.dcfn"
    out["models"][base.name] = hashlib.sha256(base.read_bytes()).hexdigest()
    out["selection"] = {}
    for pattern in ("compare_*","chance_*","margin_*","student_*","swing_*","stem_*","polish_*"):
        for file in sorted(LOCAL.glob(pattern+".json")):
            history = read(file.stem)
            if isinstance(history,list):
                key = "val" if "val" in history[0] else "dev" if "dev" in history[0] else "loss"
                if file.stem.startswith("stem_"):
                    history = history[1:]
                out["selection"][file.stem] = min(history,key=lambda r:r[key])
    (HERE / "transfer_results.json").write_text(json.dumps(out,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    run()
