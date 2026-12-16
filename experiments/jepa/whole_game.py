"""Score all native actions and bootstrap at game level. Includes an overlap audit."""
import argparse
import json
import hashlib

import numpy as np
from fresh import games
from panel import Player
from panel_score import summarize
from prepare import LOCAL, dataset
from score import money


def selected(panel, play, cube):
    return {"seed": panel["seed"][play], "cube":panel["cube"][cube],
            "y": panel["y"][play], "base":panel["base"][play]}


def report(tags, out):
    results = {}
    for name in ("unlimited","pasko","fresh"):
        rows = dataset(name)["decisions"] if name!="fresh" else games()
        panel = np.load(LOCAL / f"panel_{name}.npz")
        views = {name:(slice(None),slice(None))}
        if name=="fresh":
            d = np.load(LOCAL / "fresh_novel.npz")
            views["unseen"] = d["play"], d["cube"]
        for view,(p,c) in views.items():
            subset = selected(panel,p,c)
            results[view] = {
                "s13":summarize(subset,subset["base"],subset["cube"][:,2]),
                "paired":summarize(subset,subset["y"][:,0])}
        for tag in tags:
            if tag=="gated":
                from compact import CompactBot
                path = LOCAL / "compact_joint.bin"
                cutoff = json.loads((LOCAL / "trigger.json").read_text())["cutoff"]
                source = CompactBot("joint",trigger=cutoff)
            elif tag.startswith("compact_"):
                from compact import CompactBot
                path = LOCAL / f"{tag}.bin"
                source = CompactBot(tag.removeprefix("compact_"))
            else:
                path = LOCAL / f"native_{tag}.dcfn"
                source = Player(path)
            plays, cubes, blunders = [], [], 0
            for r in rows:
                record = money._score_entry(source,r)
                assert record and record["scored"]
                err = sum(s["error"] for s in record["scored"])
                blunders += sum(s["is_blunder"] for s in record["scored"])
                (plays if r["kind"]=="checker" else cubes).append(err)
            for view,(p,c) in views.items():
                stats = summarize(selected(panel,p,c),np.array(plays)[p],np.array(cubes)[c])
                if view==name:
                    stats["blunders"] = int(blunders)
                stats["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                print(view,tag,stats["checker"],stats["cube"],stats["pr"],stats["ci_s13"],flush=True)
                results[view][tag] = stats
            (LOCAL / f"{out}.json").write_text(json.dumps(results,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arms",nargs="+")
    parser.add_argument("--out",default="whole_game")
    args = parser.parse_args()
    report(args.arms,args.out)
