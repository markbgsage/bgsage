"""Score the extended checkers and the new unlimited cube model without search."""
import json

import numpy as np
import torch
from prepare import LOCAL, dataset
from score import cpp, pick, report
from engine import Bot, UnlimitedBlend
from cube import error, losses
from reply_score import blend


def cube_stats(bot):
    with np.load(LOCAL / "unlimited_cube.npz") as data:
        pred = bot._predict(bot.cube, data["x"])
        refs = data["refs"]
    native = UnlimitedBlend("plain").s13
    decisions = dataset("unlimited")["decisions"]
    entries = [d for d in decisions if d["kind"] == "cube"]
    race = np.array([cpp.is_race(d["board"]) for d in decisions if d["kind"] == "checker"])
    values = []
    for d in entries:
        c = native.cube_action(d["board"], cube_value=d["cube_value"], cube_owner=d["cube_owner"],
                               jacoby=True, beaver=True)
        values.append([c.equity_nd, c.equity_dt])
    values = np.array(values)
    return values, pred, refs, race


def interval(deltas, counts):
    # Resample positions together with their flags, retaining double/take dependence.
    rng = np.random.default_rng(8815)
    samples = []
    for _ in range(40):
        ids = rng.integers(len(counts), size=(100, len(counts)), dtype=np.int32)
        samples.append(500*deltas[ids].sum(1)/counts[ids].sum(1, keepdims=True))
    return np.quantile(np.concatenate(samples), [.025, .975], axis=0).T.tolist()


@torch.no_grad()
def run():
    torch.set_num_threads(1)
    bot = Bot("plain", "reply", "cuda")
    native, independent, refs, race = cube_stats(bot)
    combined = blend(native, independent)
    rows = []
    with np.load(LOCAL / "unlimited.npz") as d, np.load(LOCAL / "unlimited_base.npz") as baseline:
        np.testing.assert_allclose([d["cube_n"], d["cube_err"]], error(native, refs))
        counts = np.r_[np.ones(len(race)), refs[:, 3:].sum(1)]
        delta = []
        x = np.load(LOCAL / "unlimited.npy", mmap_mode="c")
        for arm in ["plain", "routed"]:
            if arm == "routed":
                bot = Bot("routed", "reply", "cuda")
            s = np.concatenate([bot._predict(bot.checker, part) for part in np.array_split(x, 20)])
            assert np.isfinite(s).all()
            variants = [(arm, s, independent), (arm+"_blend", blend(baseline["s13"], s), combined)]
            if arm == "routed":
                phase = np.where(np.repeat(race, d["lens"]), baseline["s13"], s)
                variants.append(("race_switch", phase, independent))
            for tag, scores, cube in variants:
                err = d["regret"][pick(scores, d["lens"])]
                row = report("unlimited", tag, d, err, error(cube, refs))
                delta.append(np.r_[err-d["s13"], losses(cube, refs)-losses(native, refs)])
                np.testing.assert_allclose(delta[-1].sum()*500/counts.sum(), row["delta_vs_s13"])
                row["perfect_cube_contribution"] = float(500*err.sum()/row["n"])
                rows.append(row)
    for row, bounds in zip(rows, interval(np.stack(delta, axis=1), counts)):
        row["paired_position_interval"] = bounds
        print(row["arm"], bounds)
    (LOCAL / "final_scores.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    run()
