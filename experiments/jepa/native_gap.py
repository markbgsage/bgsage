"""Assess whether choosing between existing moves can reach the PR target."""
import json
import numpy as np

from native_score import grade
from prepare import LOCAL, dataset
from score import pick
from engine import Bot


def diagnose():
    # Load the new weights first in a fresh process, independently of the S13 baseline.
    ds = dataset("unlimited")
    stats, err, counts = grade("paired", LOCAL / "native_paired.dcfn", ds)
    archived = json.loads((LOCAL / "paired_scores.json").read_text())["unlimited"]["paired"]
    assert stats["sha256"] == archived["sha256"]
    np.testing.assert_allclose(stats["total_pr"], archived["total_pr"], rtol=0, atol=1e-12)
    new = err[[d["kind"] == "checker" for d in ds["decisions"]]]
    d = np.load(LOCAL / "unlimited.npz")
    base = np.load(LOCAL / "unlimited_base.npz")
    x = np.load(LOCAL / "unlimited.npy", mmap_mode="r")
    candidates = [new, d["s13"]]
    for arm in ("routed", "plain"):
        bot = Bot(arm, "reply", "cuda")
        alt = np.concatenate([bot._predict(bot.checker, part) for part in np.array_split(x, 20)])
        for s in (alt, .8*base["s13"]+.2*alt):
            candidates.append(d["regret"][pick(s, d["lens"])])
    best = np.minimum.reduce(candidates)
    n = int(counts.sum())

    def contribution(errors):
        return 500*float(errors.sum())/n

    result = {"paired_checker_only": contribution(new), "oracle_six": contribution(best)}
    for name, groups in (("by_plan", d["plans"]), ("by_reference", base["tier"])):
        result[name] = {str(k): {"n": int((groups == k).sum()),
                                 "s13": contribution(d["s13"][groups == k]),
                                 "paired": contribution(new[groups == k]),
                                 "oracle_six": contribution(best[groups == k])}
                        for k in np.unique(groups)}
    # Diagnostic only. Even the choice of a different candidate per position
    # assumes access to the reference. The actual player always uses one model.
    moves = base["s13"].copy()
    best_of_k = []
    for _ in range(5):
        idx = pick(moves, d["lens"])
        e = d["regret"][idx]
        if not best_of_k:
            np.testing.assert_allclose(e, d["s13"])
            current = e
        current = np.minimum(current, e)
        best_of_k.append(contribution(current))
        moves[idx] = -1e20
    result["oracle_top_k_s13"] = best_of_k
    print(json.dumps(result, indent=2))
    (LOCAL / "native_gap.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    diagnose()
