"""Fresh games for a locked, secondary policy-agreement test. No benchmark writes."""
import gzip
import json
from prepare import LOCAL, dataset
from score import money


def build():
    from bgsage import WeightConfig
    folder = LOCAL / "fresh3"
    folder.mkdir(exist_ok=True)
    seeds = range(87160900, 87161028)
    assert not set(seeds).intersection(d["seed"] for d in dataset("unlimited")["decisions"])
    from bgsage import BgBotAnalyzer
    money._analyzer_cache["3ply:1"] = BgBotAnalyzer(weights=WeightConfig.from_model("stage13"),
                                                    eval_level="3ply", cubeful=True, parallel_threads=1)
    for i, seed in enumerate(seeds, 1):
        path = folder / f"{seed}.json.gz"
        if not path.exists():
            decisions, _ = money._simulate_and_capture(seed, 1)
            tmp = path.with_suffix(".tmp")
            with gzip.open(tmp, "wt", compresslevel=1) as out:
                json.dump(decisions, out, separators=(",", ":"))
            tmp.replace(path)
        if i % 8 == 0 or i == 1:
            print(i, "games captured", flush=True)


def games():
    rows = []
    for seed in range(87160900, 87161028):
        with gzip.open(LOCAL / "fresh3" / f"{seed}.json.gz", "rt") as f:
            rows.extend(json.load(f))
    return rows


if __name__ == "__main__":
    build()
