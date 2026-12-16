"""Offline check of a possible label source. Never use these benchmark picks in training."""
import json
import numpy as np
from prepare import LOCAL, dataset
import benchmark_money as money


def probe():
    ds = dataset("unlimited")["decisions"]
    # Some cube entries have both double and take decisions.
    # Keep all decisions for a sampled position together.
    ids = np.random.default_rng(4220).choice(len(ds), 1200, replace=False)
    teacher = money.SageBot(eval_level="3ply", model="stage13", parallel_threads=1)
    baseline = money.SageBot(eval_level="1ply", model="stage13", parallel_threads=1)
    rows = []
    for pos in ids:
        entry = ds[pos]
        a, b = [money._score_entry(bot, entry) for bot in (baseline, teacher)]
        assert a is not None and b is not None
        rows.append([len(a["scored"]), sum(s["error"] for s in a["scored"]),
                     sum(s["error"] for s in b["scored"])])
        if len(rows) % 200 == 0:
            print("label audit", len(rows), flush=True)
    rows = np.array(rows)
    def pr(t):
        return 500*t[..., 1:]/t[..., :1]
    scores = pr(rows.sum(0))
    rng = np.random.default_rng(112)
    sample = np.concatenate([pr(rows[rng.integers(len(rows), size=(100, len(rows)))].sum(1))
                             for _ in range(40)])
    out = {"positions": len(rows), "decisions": int(rows[:, 0].sum()),
           "s13_1p": scores[0], "s13_3p": scores[1],
           "intervals_by_position": np.quantile(sample, [.025, .975], axis=0).tolist()}
    print(out, flush=True)
    (LOCAL / "teacher_probe.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    probe()
