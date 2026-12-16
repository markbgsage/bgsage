"""Replay frozen choices against alternative referees. No new engine runs."""
from collections import Counter,defaultdict
import csv
import gzip
import json
import sqlite3
import subprocess

import numpy as np

from full import HERE,OUT,ROOT,DB,TAGS,LEVELS,LABELS,sample,write_json
from audit_full import check_archive,errors,verify
from report import digest


def index(rows):
    table = {r["key"]:r for r in rows}
    if len(table)!=len(rows):
        raise ValueError("Duplicate keys")
    return table


def played(ref,pick):
    if ref["kind"]=="cube":
        return ref["eval_level"].lower()=="rollout"
    return any(m["board"]==pick and m["eval_level"].lower()=="rollout" for m in ref["moves"])


def summarize(values):
    # Only differences on a scored decision contribute. Resample source games.
    counts = Counter()
    delta = defaultdict(lambda:np.zeros(2))
    for key,seed,action,d in values:
        counts[action]+=1
        counts["Swift" if d>0 else "S13" if d<0 else "ties"]+=1
        delta[seed] += [d,1]
    positions = len({v[0] for v in values})
    a = np.array(list(delta.values()))
    out = dict(positions=positions,decisions=len(values),counts=dict(counts))
    if len(a):
        out["net_equity_for_swift"] = a[:,0].sum()
        out["mean_equity_for_swift"] = a[:,0].sum()/len(values)
    if len(a)>8:
        draw = np.random.default_rng(45301).integers(len(a),size=(4000,len(a)))
        diff,n = a[draw].sum(1).T
        out["mean_interval"] = np.quantile(diff/n,[.025,.975]).tolist()
    return out


def panel_interval(values,seeds):
    totals = {s:np.array([0.,n]) for s,n in seeds.items()}
    for _,seed,_,gain in values:
        totals[seed][0] += gain*500
    data = np.array(list(totals.values()))
    idx = np.random.default_rng(45301).integers(len(data),size=(4000,len(data)))
    diff,n = data[idx].sum(1).T
    return np.quantile(diff/n,[.025,.975]).tolist()


def main():
    report = json.loads((HERE/"full_results.json").read_text())
    check_archive(report["settings"]["files"])
    cloud = OUT/"aws"/report["settings"]["truncated"]["plan"][:16]
    db = sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True)
    data = sample("unlimited",0)
    current = index(data)
    seeds = Counter()
    for r in data:
        seeds[r["seed"]] += 1 if r["kind"]=="checker" else int(r["has_double"])+int(r["has_take"])
    obj = "1796482:data/money_benchmark/benchmark.json.gz"
    old = index(json.loads(gzip.decompress(subprocess.check_output(["git","show",obj],cwd=ROOT)))["decisions"])
    xgfile = OUT/"xg_rollout.jsonl"
    xg = index([json.loads(line) for line in xgfile.read_text().splitlines() if line.strip()])
    if old.keys()!=current.keys() or not xg.keys()<=current.keys():
        raise ValueError("Mismatched keys")
    for k,r in current.items():
        for field in ("kind","board","dice","cube_value","cube_owner","has_double","has_take","seed"):
            if old[k].get(field)!=r.get(field):
                raise ValueError((k,field))
        if k in xg:
            x = xg[k]
            if x["kind"]!=r["kind"] or x["board"]!=r["board"] or sorted(x.get("dice") or [])!=sorted(r.get("dice") or []):
                raise ValueError(("XG",k))
    out = dict(legacy=obj,xg_sha256=digest(xgfile),xg_positions=len(xg),levels={})
    overlap = defaultdict(Counter)
    exported = []
    for level,label in zip(LEVELS,LABELS):
        if level not in report["levels"]:
            continue
        stats = report["levels"][level]
        pair = []
        for tag,model in zip(TAGS,("S13","Swift")):
            if level.startswith("truncated"):
                records = json.loads((cloud/f"{tag}-{level}.json").read_text())
            else:
                records = [json.loads(s) for s, in db.execute(
                    "SELECT record FROM scores WHERE level=? AND tag=?",(level,tag))]
            verify(data,records,stats[model])
            pair.append(index(records))
        groups = defaultdict(list)
        legacy_losses = np.zeros(2)
        flags = Counter()
        changed = []
        for k,r in current.items():
            picks = [p[k]["pick"] for p in pair]
            acts = ["checker"] if r["kind"]=="checker" else [
                a for a in ("double","take") if r["has_"+a]]
            previous = [errors(old[k],p) for p in picks]
            legacy_losses += [sum(e) for e in previous]
            different = [(i,a) for i,a in enumerate(acts) if a=="checker" and picks[0]!=picks[1]
                         or a!="checker" and picks[0]["should_"+a]!=picks[1]["should_"+a]]
            if not different:
                continue
            full = r["tier"]=="rollout"
            current_ok = full and all(played(r,p) for p in picks)
            xg_ok = k in xg and all(played(xg[k],p) for p in picks)
            if full and r["kind"]=="checker":
                flags[str(tuple(played(r,p) for p in picks))]+=1
            if level.startswith("truncated"):
                overlap["all"][k]+=1
                if full:
                    overlap["rollout"][k]+=1
                if r["tier"]!="3P":
                    overlap["3T_or_rollout"][k]+=1
                if xg_ok:
                    overlap["XG_rolled"][k]+=1
            changed.append(dict(key=k,actions=[a for i,a in different],tier=r["tier"],
                                S13=picks[0],Swift=picks[1],both_rolled=current_ok,xg_rolled=xg_ok))
            def add(group,ref):
                resolved = dict(ref,has_double=r.get("has_double"),has_take=r.get("has_take"))
                left,right = [errors(resolved,p) for p in picks]
                for i,a in different:
                    groups[group].append((k,r["seed"],a,left[i]-right[i]))
            add("all",r)
            add(r["tier"],r)
            add("legacy",old[k])
            if current_ok:
                add("fully_rolled",r)
            if full and not current_ok:
                add("partly_graded",r)
            if xg_ok:
                add("XG",xg[k])
                if current_ok:
                    add("common_XG",xg[k])
                    add("common_S13",r)
            if level.startswith("truncated"):
                for i,action in different:
                    def gap(ref):
                        row = dict(ref,has_double=r.get("has_double"),has_take=r.get("has_take"))
                        return errors(row,picks[0])[i]-errors(row,picks[1])[i]
                    def depth(pick):
                        if action!="checker":
                            return r.get("eval_level",r["tier"])
                        return next(m["eval_level"] for m in r["moves"] if m["board"]==pick)
                    exported.append(dict(level=label,key=k,game=r["seed"],turn=r["turn"],
                        action=action,tier=r["tier"],board=json.dumps(r["board"]),
                        dice=json.dumps(r["dice"]),cube_value=r["cube_value"],owner=r["cube_owner"],
                        S13_choice=json.dumps(picks[0]),Swift_choice=json.dumps(picks[1]),
                        S13_depth=depth(picks[0]),Swift_depth=depth(picks[1]),
                        Swift_gain_current=gap(r),Swift_gain_legacy=gap(old[k]),
                        Swift_gain_XG_rollout=gap(xg[k]) if xg_ok else ""))
        table = {g:summarize(v) for g,v in groups.items()}
        legacy_pr = 500*legacy_losses/17535
        for g,gain in [("all",stats["gain"]),("legacy",legacy_pr[0]-legacy_pr[1])]:
            if abs(table[g]["net_equity_for_swift"]*500/17535-gain)>1e-9:
                raise ValueError((label,g))
        if not np.allclose(panel_interval(groups["all"],seeds),stats["interval"]):
            raise ValueError("Original confidence interval failed to reproduce")
        out["levels"][label] = dict(results=table,legacy_pr=legacy_pr.tolist(),
            legacy_gain_interval=panel_interval(groups["legacy"],seeds),checker_coverage=dict(flags))
        write_json(OUT/f"disputed-{label}.json",changed)
        print(label,len(changed),flags,legacy_pr,flush=True)
    db.close()
    out["positions_by_number_of_truncated_levels"] = {g:dict(Counter(c.values())) for g,c in overlap.items()}
    write_json(HERE/"disputes.json",out)
    with (OUT/"rollout-disputes.csv").open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=list(exported[0]))
        writer.writeheader()
        writer.writerows(exported)
    print(out["positions_by_number_of_truncated_levels"])


if __name__=="__main__":
    main()
