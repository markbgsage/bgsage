"""Check the live 1P research adapter with the official equity-loss scorer."""
import json
import sys
import torch
from prepare import LOCAL, dataset
from engine import UnlimitedBlend
import benchmark_money as money


def replay(arm):
    bot = UnlimitedBlend(arm)
    entries = dataset("unlimited")["decisions"]
    decisions = []
    cube_s13 = []
    for d in entries:
        item = money._score_entry(bot, d)
        if item is None:
            raise ValueError(d["key"])
        decisions.append(item)
        if d["kind"] == "checker":
            cube_s13.append(item)
        else:
            bot.blend_cube = False
            cube_s13.append(money._score_entry(bot, d))
            bot.blend_cube = True
    results = {"blend": money._aggregate(decisions), "s13_cube": money._aggregate(cube_s13)}
    for key, r in results.items():
        assert r["n_decisions"] == 17535 and r["n_checker"] == 14693
        print(arm, key, r["total_pr"], r["checker_pr"], r["cube_pr"], flush=True)
    (LOCAL / f"replay_{arm}.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    torch.set_num_threads(1)
    for arm in sys.argv[1:] or ["jepa"]:
        replay(arm)
