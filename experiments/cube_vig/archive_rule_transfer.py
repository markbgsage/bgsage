"""Build, verify, or replay the frozen paired cube-vig experiment without cloud access."""
import argparse
from collections import Counter
import gzip
import hashlib
from itertools import batched
import json
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUN = ROOT / "logs/cube_vig_rule_transfer"
ARCHIVE = HERE / "artifacts_rule_transfer"
BASE = HERE / "artifacts/cube_vig_population_bounded_refresh"
SIZES = {"train": 10000, "validation": 2000, "test": 4000}
SCORES = {"money_off": (0, 0), "match_2_4": (2, 4), "match_5_3": (5, 3), "match_3_7": (3, 7)}
PLAN_SHA = "64d42af860cfe26480f2e230006023c9a5a22e304c96010f43b3c18fbf0da350"
BASE_PLAN_SHA = "c8a368fd4cbcecff48ad8f70f15771735f47c9e97857d6c480a13f11b026fa0f"
TEST_SHA = "8a5c163a1eb8f064ef2e11d227673991edfefe548271c4b6df3325e2aa2ac72e"
ID = ("split", "state", "rep", "scenario")
FIELDS = {"cl", "nd", "dt", "dp", "probs", "cf_policy_cl", "native_nd_se",
          "native_dt_se", "native_cl_se", "cl_scalar", "dead", "seed"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def dump(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def json_bytes(value):
    return (json.dumps(value, indent=2, allow_nan=False) + "\n").encode()


def contents(path):
    raw = path.read_bytes()
    return gzip.decompress(raw) if path.suffix == ".gz" else raw


def lines(raw):
    return (json.loads(line) for line in raw.splitlines())


def describe(path):
    raw = path.read_bytes()
    info = dict(sha256=digest(raw), bytes=len(raw))
    if path.suffix == ".gz":
        payload = gzip.decompress(raw)
        info.update(content_sha256=digest(payload), content_bytes=len(payload))
    return info


def pack(path, raw):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(gzip.compress(raw, compresslevel=6, mtime=0) if path.suffix == ".gz" else raw)
    tmp.replace(path)


def raw_rows(jobs, identity):
    for i, chunk in enumerate(batched(jobs, 16)):
        shard = json.loads((RUN/"aws/results"/f"{i:06}.json").read_bytes())
        require(shard["identity"] == identity, f"Mixed rollout identities at {i}")
        for row, job in zip(shard["rows"], chunk, strict=True):
            require(all(row[k] == job[k] for k in ID), f"Unmatched job at {i}")
            # Persist every statistical output without the per-job wall time.
            payload = {k: v for k, v in row["payload"].items() if k != "seconds"}
            yield {**{k: row[k] for k in ID}, "payload": payload}


def build():
    files, inputs, locks = {}, {}, {}

    def add(name, raw):
        path = ARCHIVE/name
        pack(path, raw)
        files[name] = describe(path)

    def source(path):
        inputs[path.relative_to(HERE).as_posix()] = describe(path)

    for split, size in SIZES.items():
        lock = json.loads((RUN/"predictions"/f"{split}.lock.json").read_bytes())
        raw = (RUN/"predictions"/f"{split}.jsonl").read_bytes()
        require(size*5 == lock["rows"] == raw.count(b"\n") and digest(raw) == lock["predictions_sha256"],
                f"Prediction freeze failed for {split}")
        for path, key in ((BASE/split/"draw.jsonl.gz", "draw_sha256"),
                          (BASE/"models"/f"{split}_predictions.jsonl.gz", "base_sha256")):
            source(path)
            require(digest(contents(path)) == lock[key], f"Frozen input changed: {path}")
        locks[split] = lock
        add(f"forecasts/{split}.jsonl.gz", raw)
    for path in (BASE/"test/benchmark.jsonl.gz", BASE/"test/labels/batches.sqlite.gz",
                 BASE/"aws/cloud_plan.jsonl.gz"):
        source(path)
    plan = (RUN/"aws/cloud_plan.jsonl").read_bytes()
    require(digest(plan) == PLAN_SHA, "Wrong rollout plan")
    add("plan.jsonl.gz", plan)
    identity = json.loads((RUN/"aws/results/000000.json").read_bytes())["identity"]
    add("batches.jsonl.gz", b"".join(map(dump, raw_rows(lines(plan), identity))))
    for local, name in (("native/forced_take_audit.jsonl", "audits/independent_branches.jsonl.gz"),
                        ("native/forced_take_summary.json", "audits/independent_branches.json"),
                        ("native/parity.json", "audits/reference_parity.json"),
                        ("predictions/public_api_audit.json", "audits/prediction_parity.json"),
                        ("scores.json", "scores.json")):
        raw = (RUN/local).read_bytes()
        add(name, raw if name.endswith(".gz") else json_bytes(json.loads(raw)))
    manifest = dict(schema=1, split_turns=SIZES, settings={"money_on": [0, 0], **SCORES},
                    prediction_locks=locks, reference=identity, original_plan_sha256=BASE_PLAN_SHA,
                    paired_plan_sha256=PLAN_SHA, occurrence_references_sha256=digest(contents(RUN/"test_references.jsonl.gz")),
                    files=files, reused_inputs=inputs)
    pack(ARCHIVE/"manifest.json", json_bytes(manifest))


def expected_plan():
    raw = contents(BASE/"aws/cloud_plan.jsonl.gz")
    require(digest(raw) == BASE_PLAN_SHA, "Wrong original replicate plan")
    for base in lines(raw):
        if base["split"] != "test":
            continue
        for scenario, (a, b) in SCORES.items():
            yield dict(base, scenario=scenario, away1=a, away2=b, is_crawford=False,
                       can_offer=base["can_offer"] and (not a or base["cube_value"] < a),
                       jacoby=False, beaver=False)


def pre_crawford_table():
    # Each of our source scores is at least two-away on both sides. Every
    # nonterminal result, including a newly reached one-away, uses MET_PRE.
    source = (ROOT/"cpp/src/match_equity.cpp").read_text(encoding="utf8")
    table = source.split("MET_PRE = {{", 1)[1].split("}};", 1)[0]
    rows = re.findall(r"\{\{\s*([\d.f, ]+?)\s*\}\}", table)
    result = [[float(v.strip().removesuffix("f")) for v in r.split(",")] for r in rows]
    require(len(result) == 25 and all(len(r) == 25 for r in result), "Cannot read the engine's MET")
    return result


def verify():
    manifest = json.loads((ARCHIVE/"manifest.json").read_bytes())
    for directory, key in ((ARCHIVE, "files"), (HERE, "reused_inputs")):
        for name, description in manifest[key].items():
            require(describe(directory/name) == description, f"Digest mismatch: {name}")
    for split, size in SIZES.items():
        raw = contents(ARCHIVE/f"forecasts/{split}.jsonl.gz")
        require(digest(raw) == manifest["prediction_locks"][split]["predictions_sha256"], f"Changed {split} forecasts")
        if split == "test":
            require(digest(raw) == TEST_SHA, "Wrong held-out forecast lock")
        draws = lines(contents(BASE/split/"draw.jsonl.gz"))
        turns = 0
        for r, group in zip(draws, batched(lines(raw), 5), strict=True):
            require(tuple(f["scenario"] for f in group) == ("money_on", *SCORES), r["id"])
            for f in group:
                require(all(r[k] == f[k] for k in ("id", "group", "split", "owner", "cube_value"))
                        and r["sampling_state_id"] == f["state"], f"Misaligned {r['id']}")
            turns += 1
        require(turns == size, f"Wrong split size: {split}")
    raw_plan = contents(ARCHIVE/"plan.jsonl.gz")
    require(digest(raw_plan) == PLAN_SHA, "Wrong paired plan")
    table, states, n = pre_crawford_table(), Counter(), 0
    audit = {"max_match_cl_error": 0., "max_mwc_error": 0., "max_money_cl_error": 0., "dead_batches": 0}
    for base, j, r in zip(expected_plan(), lines(raw_plan), lines(contents(ARCHIVE/"batches.jsonl.gz")), strict=True):
        p = r["payload"]
        a, b = SCORES[j["scenario"]]
        stake, owner = j["cube_value"], j["owner"]
        require(base == j and all(r[k] == j[k] for k in ID) and j["seed"] == p["seed"], "Wrong replicate")
        require(set(p) == (FIELDS | {"cl_mwc"} if a else FIELDS), "Wrong label schema")
        w, gw, bw, gl, bl = p["probs"]
        require(all(math.isfinite(x) for v in p.values() for x in (v if isinstance(v, list) else [v]) if x is not None)
                and 0 <= bw <= gw <= w <= 1 and 0 <= bl <= gl <= 1-w+1e-7, "Impossible probabilities")
        dead = bool(a and (owner == "opponent" or a <= stake) and (owner == "player" or b <= stake))
        require(p["dead"] == dead and abs(p["dp"] - 1) < 2e-5 and (p["dt"] is None) == dead and
                (not dead or (not j["can_offer"] and p["nd"] == p["cl"])), "Invalid cube branch")
        probs = (w-gw, gw-bw, bw, 1-w-gl, gl-bl, bl)
        if a:
            win = [1. if a <= k*stake else table[a-k*stake-1][b-1] for k in (1, 2, 3)]
            loss = [0. if b <= k*stake else table[a-1][b-k*stake-1] for k in (1, 2, 3)]
            mwc = sum(x*y for x, y in zip(probs, win+loss, strict=True))
            eq = (2*mwc-win[0]-loss[0])/(win[0]-loss[0])
            audit["max_mwc_error"] = max(audit["max_mwc_error"], abs(mwc-p["cl_mwc"]))
            audit["max_match_cl_error"] = max(audit["max_match_cl_error"], abs(eq-p["cl"]))
        else:
            eq = 2*w-1+gw+bw-gl-bl
            audit["max_money_cl_error"] = max(audit["max_money_cl_error"], abs(eq-p["cl"]))
        audit["dead_batches"] += dead
        n += 1
        states[j["state"], j["scenario"]] += 1
    require(n == 62512 and len(states) == 3907*4 and set(states.values()) == {4}, "Incomplete reference coverage")
    require(max(audit[k] for k in audit if k.startswith("max_")) < 2e-5, "Cubeless settlement mismatch")
    print(json.dumps(dict(forecast_rows=80000, fresh_batches=n, **audit), indent=2), flush=True)
    return manifest


def replay(destination):
    """Recreate both scores and the turn-level reference ledger with only archived inputs."""
    import score_rule_transfer as score
    import score_rule_transfer_forced_take as branches
    from threadpoolctl import threadpool_limits
    manifest = verify()
    with TemporaryDirectory() as temp:
        root = Path(temp)
        run = root/"logs/cube_vig_rule_transfer"
        run.mkdir(parents=True)
        benchmark = BASE/"test/benchmark.jsonl.gz"
        copy = root/benchmark.relative_to(ROOT)
        copy.parent.mkdir(parents=True)
        copy.write_bytes(benchmark.read_bytes())
        dest = run if destination is None else destination
        dest.mkdir(parents=True, exist_ok=True)
        (run/"predictions").mkdir()
        (run/"aws/results").mkdir(parents=True)
        (run/"native").mkdir()
        (run/"predictions/test.jsonl").write_bytes(contents(ARCHIVE/"forecasts/test.jsonl.gz"))
        (run/"aws/cloud_plan.jsonl").write_bytes(contents(ARCHIVE/"plan.jsonl.gz"))
        (run/"native/forced_take_audit.jsonl").write_bytes(contents(ARCHIVE/"audits/independent_branches.jsonl.gz"))
        for i, chunk in enumerate(batched(lines(contents(ARCHIVE/"batches.jsonl.gz")),16)):
            (run/"aws/results"/f"{i:06}.json").write_bytes(dump(dict(identity=manifest["reference"], rows=chunk)))
        score.DATA = copy.parents[1]
        score.RUN = branches.RUN = run
        with threadpool_limits(1):
            score.main()
            sensitivity = branches.compute()
        require(json.loads((run/"scores.json").read_bytes()) == json.loads((ARCHIVE/"scores.json").read_bytes())
                and sensitivity == json.loads((ARCHIVE/"audits/independent_branches.json").read_bytes()),
                "The archived scores did not reproduce exactly")
        require(digest(contents(run/"test_references.jsonl.gz")) == manifest["occurrence_references_sha256"],
                "The reconstructed per-turn references differ")
        if destination is not None:
            for name in ("scores.json", "test_references.jsonl.gz"):
                (dest/name).write_bytes((run/name).read_bytes())
            (dest/"independent_branches.json").write_bytes(json_bytes(sensitivity))
    print("All scores, independent-branch scores, and all 20,000 references reproduced.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("build", "verify", "replay"))
    cli.add_argument("--output", type=Path, help="Keep the replayed score reports and per-turn reference ledger")
    args = cli.parse_args()
    if args.action == "build":
        build()
        verify()
    elif args.action == "verify":
        verify()
    else:
        replay(args.output)
