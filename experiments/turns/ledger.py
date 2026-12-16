"""Gather the frozen accuracy results. Only aggregate data leave local/."""
import hashlib
import json
import zipfile
import numpy as np
from base import DATA,HERE,OUT


def read(tag):
    return json.loads((OUT/(tag+".json")).read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    p = np.load(OUT/"parents.npz")
    n = p["n"]
    start = n.cumsum()-n
    mined = np.load(OUT/"mine_large_1.npz")
    v = mined["pred"][1]
    labels,roll = read("labels_large_1"),read("roll_large_1")
    held = {r[0] for r in labels[::5]}
    assert len(held)==820
    audit = dict(turns=len(n),legal_moves=len(v),
                 strict_disagreement=int((v[start]<np.maximum.reduceat(v,start)).sum()),
                 queried=len(labels),deep_switches=sum(int(np.argmax(r[2])!=0) for r in labels),
                 depth_positions=sum(len(r[1]) for r in labels),
                 held_parents=len(held),rollout_pairs=len(roll),
                 rollout_train=sum(r[0] not in held for r in roll))
    assert audit["turns"]==len(set(map(bytes,p["b"])))
    histories = ["large_0","large_1","wide_0","wide_1","double_large_1","double_wide_1",
                 "large_1_student","large_1_adapt","large_1_search","large_1_replay"]
    checkpoints = {}
    for tag in histories:
        key = "dev" if tag.startswith("double") else "loss"
        path = OUT/f"{tag}.pt"
        best = min(read(tag),key=lambda r:r[key])
        checkpoints[tag] = dict(selected=best,sha256=digest(path),bytes=path.stat().st_size)
    results = {}
    for path in sorted(OUT.glob("results_*.json")):
        r = read(path.stem)
        for tag,sha in r.pop("models",{}).items():
            assert sha==checkpoints[tag]["sha256"]
        results[path.stem[8:]] = r
    verified = {}
    for tag in ("official_large_1_large_1","checked_large_1_wide_1_large_1",
                "checked_large_1_search_wide_1_large_1","checked_large_1_replay_wide_1_large_1",
                "checked_large_1_wide_1_large_1_wide_1","checked_large_1_search_wide_1_large_1_wide_1"):
        key = tag.split("_",1)[1]
        if key.endswith("_large_1_wide_1"):
            key = key[:-len("_large_1_wide_1")]+"_large_1+wide_1"
        rows = read(tag)
        for suite,metrics in rows.items():
            raw = results[key][suite]["turn"]
            assert raw["n"]==metrics["n_decisions"]
            assert abs(raw["pr"]-metrics["total_pr"])<1e-8, (tag,suite,raw["pr"],metrics["total_pr"])
        verified[key] = rows
    # Per-tier contributions describe the experimental panel, never a routing signal.
    coverage = {}
    tiers = np.load(DATA/"unlimited_base.npz")["tier"]
    panel = np.load(DATA/"unlimited.npz")
    for key in ("large_1_large_1","large_1_wide_1_large_1","large_1_search_wide_1_large_1","large_1_replay_wide_1_large_1"):
        x = np.load(OUT/f"{key}_unlimited.npz")["turn"]
        order = np.cumsum(panel["lens"])-panel["lens"]
        n = int(panel["cube_n"])+len(order)
        estimates = np.empty_like(order,dtype=float)
        regret = panel["regret"]
        length = panel["lens"]
        for i,offset in enumerate(order):
            sl = slice(offset,offset+length[i])
            estimates[i] = regret[sl][x[sl].argmax()]
        coverage[key] = {t:float(500*estimates[tiers==t].sum()/n) for t in np.unique(tiers)}
    report = dict(engine="0c4b3be3963ae26713b4943a6608b97fbfbfe8b4",checkpoints=checkpoints,
                  active=audit,results=results,official=verified,checker_contributions=coverage,
                  fresh_rollouts=read("new_dice"))
    (HERE/"results.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    # Preserve exact weights separately from regenerable scratch arrays.
    # The cube loader needs the original large encoder configuration.
    weights = ["large_1_replay","wide_1","double_large_1","large_1","large_1_search"]
    with zipfile.ZipFile(OUT/"teachers.zip","w") as archive:
        archive.write(HERE/"results.json","results.json")
        for tag in weights:
            archive.write(OUT/f"{tag}.pt",f"{tag}.pt")
    with zipfile.ZipFile(OUT/"teachers.zip") as archive:
        for tag in weights:
            assert hashlib.sha256(archive.read(f"{tag}.pt")).hexdigest()==checkpoints[tag]["sha256"]
    print(audit,coverage,flush=True)


if __name__=="__main__":
    build()
