"""Independently grade saved actions and verify the complete set of benchmark keys."""
import hashlib
import json
import math
import sqlite3
import zipfile
from full import HERE,OUT,DB,TAGS,LEVELS,inputs,sample,write_json
from report import compare


def check_archive(expected):
    """Audit saved actions only. New scoring still requires the exact live sources."""
    current = inputs()
    source = "python/bgsage/direct_cubeful.py"
    if current[source] != expected[source]:
        # The Stage 14 integration changed this wrapper after the benchmark.
        with zipfile.ZipFile(OUT / "duel/duel.zip") as archive:
            current[source] = hashlib.sha256(archive.read(source)).hexdigest()
        print("Checking the archived prototype's direct_cubeful.py")
    if current != expected:
        raise ValueError("Inputs changed")


def errors(row,pick):
    if row["kind"]=="checker":
        values = {tuple(m["board"]):m["equity"] for m in row["moves"]}
        return [max(values.values())-values[tuple(pick)]]
    nd,dt,dp = (row["equity_"+s] for s in ("nd","dt","dp"))
    offered = min(dt,dp)
    result = []
    if row.get("has_double"):
        result.append(max(nd,offered)-(offered if pick["should_double"] else nd))
    if row.get("has_take"):
        result.append((dt if pick["should_take"] else dp)-offered)
    return result


def verify(rows,records,stats):
    if len(rows)!=len(records) or len({r["key"] for r in rows})!=len(rows):
        raise ValueError("Coverage mismatch")
    by_key = {s["key"]:s for s in records}
    groups = dict(checker=[],cube=[])
    for r in rows:
        scored = by_key[r["key"]]
        actual = errors(r,scored["pick"])
        expected = [s["error"] for s in scored["scored"]]
        if len(actual)!=len(expected) or any(abs(a-b)>1.e-9 for a,b in zip(actual,expected)):
            raise ValueError((r["key"],actual,expected))
        groups[r["kind"]].extend(actual)
    all_values = groups["checker"]+groups["cube"]
    for kind,values in {**groups,"total":all_values}.items():
        pr = 500*math.fsum(values)/len(values)
        if abs(pr-stats[kind+"_pr"])>1.e-10:
            raise ValueError((kind,pr,stats[kind+"_pr"]))
    return len(all_values)


def main():
    db = sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)
    old = json.loads((HERE/"results.json").read_text())
    new = json.loads((HERE/"full_results.json").read_text())
    check_archive(new["settings"]["files"])
    tiers = {}
    for suite in ("pasko","unlimited"):
        rows = sample(suite,0)
        levels = old[suite] if suite=="pasko" else new["levels"]
        for level in levels:
            pair = []
            for tag,model in zip(TAGS,("S13","Swift")):
                prior = None
                if level in LEVELS[:3]:
                    t = "S13" if tag=="S13" else old[suite][level]["tag"]
                    f = OUT/f"native-{t}-{suite}-{level}-0-0-0of1.json"
                    prior = json.loads(f.read_text())["rows"]
                if suite=="unlimited":
                    if level.startswith("truncated") and "truncated" in new["settings"]:
                        cloud = OUT/"aws"/new["settings"]["truncated"]["plan"][:16]
                        records = json.loads((cloud/f"{tag}-{level}.json").read_text())
                        n_games = {"truncated1":16,"truncated2":3,"truncated3":1}[level]
                        previous = tag if tag=="S13" else old[suite][level]["tag"]
                        f = OUT/f"native-{previous}-{suite}-{level}-{n_games}-0-0of1.json"
                        if f.exists():
                            by_key = {r["key"]:r["pick"] for r in records}
                            earlier = json.loads(f.read_text())["rows"]
                            changes = sum(by_key[r["key"]]!=r["pick"] for r in earlier)
                            print(level,model,"changed vs local",changes,"of",len(earlier))
                    else:
                        records = [json.loads(s) for s, in db.execute(
                            "SELECT record FROM scores WHERE level=? AND tag=?",(level,tag))]
                    if prior is not None:
                        picks = {r["key"]:r["pick"] for r in prior}
                        changed = sum(r["pick"]!=picks[r["key"]] for r in records)
                        if changed:
                            raise ValueError((level,tag,"changed picks",changed))
                else:
                    records = prior
                n = verify(rows,records,levels[level][model])
                print(suite,level,model,n,"verified",flush=True)
                if suite=="unlimited":
                    pair.append({r["key"]:r for r in records})
            if pair:
                breakdown = tiers[level] = {}
                for tier,size in [("3P",8266),("3T",3363),("rollout",5906)]:
                    subset = [r for r in rows if r["tier"]==tier]
                    if any(r["reference_player"]!="stage13" for r in subset):
                        raise ValueError("Reference player changed")
                    stats = compare(subset,*[[tab[r["key"]] for r in subset] for tab in pair])
                    if stats["n"]!=size:
                        raise ValueError((level,tier,stats["n"]))
                    breakdown[tier] = stats
                delta = sum(t["gain"]*t["n"] for t in breakdown.values())/17535
                if abs(delta-levels[level]["gain"])>1.e-10:
                    raise ValueError("Tier gains failed to reconcile")
                print(level,"full reference only",breakdown["rollout"]["gain"])
    db.close()
    write_json(HERE/"reference_tiers.json",tiers)


if __name__=="__main__":
    main()
