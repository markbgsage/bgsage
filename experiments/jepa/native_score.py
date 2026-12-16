"""Grade exported files through the unchanged native 1P analyzer."""
import argparse
import hashlib
import json
import numpy as np

from prepare import LOCAL, dataset
from score import money
from bgsage import DirectCubefulAnalyzer
from final_score import interval
from freeze_data import BASE


def grade(tag, path, ds):
    # Reuse the standard Jacoby + beaver adapter, changing only the weights file.
    class Candidate(money.SageBot):
        def __init__(self):
            self.eval_level = "1ply"
            self._analyzer = DirectCubefulAnalyzer(dcfn_path=str(path), eval_level="1ply",
                                                   parallel_threads=1)

        def checker_play(self, board, die1, die2, cube_value, cube_owner):
            return self._analyzer.checker_play(board, die1, die2, cube_value=cube_value,
                                               cube_owner=cube_owner, jacoby=True, beaver=True)
    bot = Candidate()
    records = [money._score_entry(bot, d) for d in ds["decisions"]]
    assert all(records)
    stats = money._aggregate(records)
    assert stats["n_decisions"] == ds["meta"]["n_decisions"]
    err = np.array([sum(s["error"] for s in r["scored"]) for r in records])
    counts = np.array([len(r["scored"]) for r in records])
    stats.pop("by_game_plan")
    stats["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    print(tag, stats["checker_pr"], stats["cube_pr"], stats["total_pr"], flush=True)
    return stats, err, counts


def run(arms, suite):
    ds = dataset(suite)
    base, ref, counts = grade("S13", BASE, ds)
    if suite == "unlimited":
        with np.load(LOCAL / "unlimited.npz") as check:
            np.testing.assert_allclose(base["total_error"], check["s13"].sum()+check["cube_err"])
    results = {"S13": base}
    diffs = []
    for tag in arms:
        stats, err, other = grade(tag, LOCAL / f"native_{tag}.dcfn", ds)
        np.testing.assert_array_equal(other, counts)
        stats["improved_positions"] = int((err < ref).sum())
        stats["worsened_positions"] = int((err > ref).sum())
        stats["delta"] = stats["total_pr"]-base["total_pr"]
        diffs.append(err-ref)
        results[tag] = stats
    for tag, ci in zip(arms, interval(np.stack(diffs, 1), counts)):
        results[tag]["paired_interval"] = ci
        print(tag, ci)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arms", nargs="+")
    parser.add_argument("--out", default="native_scores")
    args = parser.parse_args()
    result = {}
    for suite in ("unlimited", "pasko"):
        result[suite] = run(args.arms, suite)
        (LOCAL / f"{args.out}.json").write_text(json.dumps(result, indent=2))
