"""Compare public 1P decisions with their frozen forecasts at five rule settings."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = HERE / "artifacts_rule_transfer"
DRAW = HERE / "artifacts/cube_vig_population_bounded_refresh/test/draw.jsonl.gz"
SCENARIOS = {"money_on": (0, 0), "money_off": (0, 0), "match_2_4": (2, 4),
             "match_5_3": (5, 3), "match_3_7": (3, 7)}
TOL = 3e-6


def read_locked(path, digest):
    with gzip.open(path, "rb") as stream:
        content = stream.read()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError(f"Held-out data differs from the recorded digest: {path}")
    return [json.loads(line) for line in content.splitlines()]


def match_forecasts(implementation):
    if implementation == "oracle":
        return {}, {}
    archive = HERE / "artifacts_match_fast"
    lock = json.loads((archive / "match_fast_test.lock.json").read_bytes())
    if hashlib.sha256((archive / "selected_model.json").read_bytes()).hexdigest() != lock["model_sha256"]:
        raise ValueError("Selected match parameters differ from the forecast lock")
    rows = read_locked(archive / "match_fast_test.jsonl.gz", lock["predictions_sha256"])
    forecasts = {(r["id"], r["state"], r["scenario"]): r["model"] for r in rows}
    if len(forecasts) != len(rows) or len(rows) != lock["rows"]:
        raise ValueError("Incomplete match model forecast archive")
    return forecasts, lock


def projected(result):
    return {"cl": result.cubeless_equity, "nd": result.equity_nd, "effective_dt": result.equity_dt,
            "dp": result.equity_dp, "cf": result.optimal_equity, "vig": result.optimal_equity - result.cubeless_equity,
            "double": result.should_double, "take": result.should_take, "beaver": result.is_beaver}


def replay(positions, predictions, rules, engine, batch_cube_action, weights, threads, fast):
    # Run an independently constructed scalar call as well as the batch evaluator.
    batch = batch_cube_action(positions, weights=weights, cube_vig="branch_net", n_threads=threads, **rules)
    errors = {api: Counter() for api in ("batch", "scalar")}
    failures = Counter()
    examples = []
    for position, prediction, batched in zip(positions, predictions, batch, strict=True):
        model = prediction["roll21" if position["away1"] else "static"]
        if fast and position["away1"]:
            model = fast[(prediction["id"], prediction["state"], prediction["scenario"])]
        expected = {key: model[key] for key in ("nd", "cf", "vig", "double", "take", "beaver")}
        expected.update(cl=prediction["cl_1p"], dp=1., effective_dt=model["dt"] * (2 if model["beaver"] else 1))
        for api, decision in (("batch", batched), ("scalar", engine.cube_action(**position, **rules))):
            for field, actual in projected(decision).items():
                error = abs(actual - expected[field])
                if not math.isfinite(error):
                    raise ValueError(f"Nonfinite {api} {field} for {prediction['id']}")
                errors[api][field] = max(errors[api][field], error)
                if error > TOL:
                    failures[f"{api}.{field}"] += 1
                    if len(examples) < 8:
                        examples.append(dict(id=prediction["id"], api=api, field=field,
                                             native=actual, frozen=expected[field]))
    return dict(positions=len(positions), can_offer=sum(r["can_offer"] for r in predictions),
                dead=sum(r["nd_dead"] for r in predictions), exact=sum(r["exact"] for r in predictions),
                max_errors=errors, failures=failures, examples=examples)


def timings(positions, rules, engines, count):
    # Sample at evenly spaced indices across the occurrence-weighted test set.
    sample = [positions[i * len(positions) // count] for i in range(count)]
    result = {}
    for name, engine in engines.items():
        engine.cube_action(**sample[0], **rules)
        elapsed = []
        for pos in sample:
            start = time.perf_counter_ns()
            engine.cube_action(**pos, **rules)
            elapsed.append((time.perf_counter_ns() - start) / 1000)
        result[name] = dict(median_us=statistics.median(elapsed), mean_us=statistics.mean(elapsed))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=ROOT / "build", help="Directory containing the Python extension")
    parser.add_argument("--implementation", choices=("fast", "oracle"), default="fast",
                        help="Use fast for the current branch_net or oracle for the historical b640d97 extension")
    parser.add_argument("--limit", type=int, default=4000, help="Number of original draw occurrences per scenario")
    parser.add_argument("--threads", type=int, default=8, help="Threads for the public batch API")
    parser.add_argument("--timing-count", type=int, default=96, help="Timed scalar decisions per scenario and model")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    args = parser.parse_args()
    if not 1 <= args.limit <= 4000 or args.threads < 1 or args.timing_count < 0:
        parser.error("Expected 1–4,000 occurrences, positive threads and a nonnegative timing count")
    build = args.build.resolve()
    sys.path[:0] = [str(build), str(ROOT / "python")]
    if os.name == "nt":
        dirs = [build]
        if cuda := os.environ.get("CUDA_PATH"):
            dirs.extend((Path(cuda) / "bin", Path(cuda) / "bin/x64"))
        dll_handles = [os.add_dll_directory(str(d)) for d in dirs if d.is_dir()]
    import bgbot_cpp
    from bgsage import BgBotAnalyzer, WeightConfig, batch_cube_action
    from bgsage.weights import bearoff_db_path

    extension = Path(bgbot_cpp.__file__).resolve()
    if extension.parent != build:
        raise ValueError(f"Expected the native extension in {build}, imported {extension}")
    manifest = json.loads((ARCHIVE / "manifest.json").read_bytes())
    lock = manifest["prediction_locks"]["test"]
    draw = read_locked(DRAW, lock["draw_sha256"])
    forecasts = read_locked(ARCHIVE / "forecasts/test.jsonl.gz", lock["predictions_sha256"])
    fast, fast_lock = match_forecasts(args.implementation)
    if len(draw) != lock["turns"] or len(forecasts) != lock["rows"]:
        raise ValueError("Incomplete benchmark")
    weights = WeightConfig.from_model("stage11r")
    assets = {Path(w).name: hashlib.sha256(Path(w).read_bytes()).hexdigest() for w in weights.weight_paths_list}
    if assets != manifest["reference"]["weights"] or hashlib.sha256(Path(bearoff_db_path()).read_bytes()).hexdigest() != manifest["reference"]["bearoff_sha256"]:
        raise ValueError("Checker weights or bearoff DB differ from the benchmark")
    engines = {model: BgBotAnalyzer(weights=weights, eval_level="1ply", cube_vig=model, parallel_threads=1)
               for model in ("janowski", "branch_net")}
    report = dict(implementation=args.implementation, match_forecast_lock=fast_lock,
                  tolerance=TOL, native_sha256=hashlib.sha256(extension.read_bytes()).hexdigest(),
                  forecasts_sha256=lock["predictions_sha256"], draw_sha256=lock["draw_sha256"],
                  scalar_timing_count=min(args.limit, args.timing_count), scenarios={})
    for scenario, (away1, away2) in SCENARIOS.items():
        preds = [p for p in forecasts if p["scenario"] == scenario]
        if [(p["id"], p["state"]) for p in preds] != [(d["id"], d["sampling_state_id"]) for d in draw]:
            raise ValueError(f"Position identities differ for {scenario}")
        positions = [dict(board=d["board"], cube_value=d["cube_value"], cube_owner=d["owner"],
                          away1=away1, away2=away2) for d in draw[:args.limit]]
        rules = dict(jacoby=scenario == "money_on", beaver=scenario == "money_on")
        result = replay(positions, preds[:args.limit], rules, engines["branch_net"], batch_cube_action,
                        weights, args.threads, fast)
        if args.timing_count:
            result["scalar_latency"] = timings(positions, rules, engines, report["scalar_timing_count"])
        report["scenarios"][scenario] = result
        print(scenario, json.dumps(result), flush=True)
    report["passed"] = all(not r["failures"] for r in report["scenarios"].values())
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
