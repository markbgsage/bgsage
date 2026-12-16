"""Worker-side inference. Receives positions without reference moves or equities."""
import json
import os
import sys
os.environ["SWIFT_BUILD"] = "1"
from bench import player,cpp


def predict(tag,level,entries):
    threads = int(os.environ["BGBOT_MULTIPLY_THREADS"])
    bot = player(tag,level,threads)
    picks = []
    for e in entries:
        b,v,o = e["board"],e["cube_value"],e["cube_owner"]
        if e["kind"]=="checker":
            a = bot.checker_play(b,*e["dice"],v,o)
            pick = list(a[0].board)
        else:
            a = bot.cube_action(b,v,o)
            pick = dict(should_double=bool(a.should_double),should_take=bool(a.should_take))
        picks.append((e["key"],pick))
    return dict(tag=tag,level=level,threads=threads,picks=picks,
                vnni=bool(bot._analyzer.engine.uses_avx_vnni))


if __name__=="__main__":
    print(json.dumps(predict(**json.load(sys.stdin)),allow_nan=False))
