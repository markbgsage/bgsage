"""Unlimited 1P only. Keep cube decisions fixed and assess independent and blended checkers."""
import json
import sys
import numpy as np
from prepare import LOCAL, dataset
from score import money, cpp, pick, report


def baseline():
    bot = money.SageBot(eval_level="1ply", model="stage13", parallel_threads=1)
    values, tiers, gaps = [], [], []
    cubes = []
    for d in dataset("unlimited")["decisions"]:
        if d["kind"] != "checker":
            cubes.extend(money._score_entry(bot, d)["scored"])
            continue
        moves = bot.checker_play(d["board"], *d["dice"], d["cube_value"], d["cube_owner"])
        legal = cpp.possible_moves(d["board"], *d["dice"])
        by_board = {tuple(m.board): m.equity for m in moves}
        s = np.array([by_board[tuple(b)] for b in legal])
        # Preserve native first choice even on exact ties.
        s[legal.index(list(moves[0].board))] += 1e-12
        values.extend(s)
        tiers.append(d["tier"])
        gaps.append(moves[0].equity-moves[1].equity)
    with np.load(LOCAL / "unlimited.npz") as d:
        err = d["regret"][pick(np.array(values), d["lens"])]
        np.testing.assert_allclose(err, d["s13"])
        np.testing.assert_allclose(sum(c["error"] for c in cubes), d["cube_err"])
        for k in ("double", "take"):
            losses = [c["error"] for c in cubes if c["sub"] == k]
            print(k, len(losses), 500*np.mean(losses), "contribution", 500*sum(losses)/17535)
        for name in np.unique(tiers):
            losses = err[np.array(tiers) == name]
            print(name, len(losses), 500*losses.mean(), "contribution", 500*losses.sum()/17535)
    np.savez(LOCAL / "unlimited_base.npz", s13=values, tier=tiers, gap=gaps)


def blend(base, alternative):
    return .8*base + .2*alternative


def run(extend=False):
    import torch
    from reply_model import ReplyScorer, RoutedScorer
    torch.set_num_threads(1)
    with np.load(LOCAL / "unlimited.npz") as d, np.load(LOCAL / "unlimited_base.npz") as baseline:
        x = torch.from_numpy(np.load(LOCAL / "unlimited.npy", mmap_mode="c"))
        results = []
        choices = []
        def add(name, scores):
            assert np.isfinite(scores).all()
            idx = pick(scores, d["lens"])
            err = d["regret"][idx]
            row = report("unlimited", name, d, err)
            row["changed"] = int((idx != choices[0]).sum()) if choices else 0
            row["improved"] = int((err < d["s13"]).sum())
            row["worsened"] = int((err > d["s13"]).sum())
            row["oracle_pair_checker_pr"] = float(500*np.minimum(err, d["s13"]).mean())
            row["checker_contribution"] = float(500*err.sum()/row["n"])
            row["by_tier_contribution"] = {
                t: float(500*err[baseline["tier"] == t].sum()/row["n"])
                for t in np.unique(baseline["tier"])}
            results.append(row)
            choices.append(idx)

        base = baseline["s13"]
        add("s13", base)
        for arm in (("routed", "plain") if extend else ("jepa", "control")):
            ck = torch.load(LOCAL / f"reply_{arm}.pt", weights_only=True, map_location="cpu")
            net = RoutedScorer() if arm == "routed" else ReplyScorer()
            net.load_state_dict(ck["weights"])
            net.eval().cuda()
            with torch.no_grad():
                s = torch.cat([net(batch.cuda().float())[0] for batch in x.split(16384)]).cpu().numpy()
            add(arm, s)
            add(arm + "_blend", blend(base, s))
        path = "extended_results.json" if extend else "reply_results.json"
        (LOCAL / path).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    if "--baseline" in sys.argv:
        baseline()
    else:
        run("--extend" in sys.argv)
