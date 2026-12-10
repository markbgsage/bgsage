"""Build, push, register, and pilot-verify the isolated cubeful-20261210 Parallelizor worker image.

Safety guarantees:
- Never overwrites parallelizor-worker:latest.
- Tags image as parallelizor-worker:cubeful-20261210 and pins task/job definitions by sha256 digest.
- Runs a 2-task Fargate Spot pilot via Parallelizor and verifies 0 running workers afterward.
"""
from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from aws_inspect_and_pilot import load_aws_creds_if_needed  # noqa: E402

REGION = "us-east-1"
ACCOUNT = "767828769860"
REPO = f"{ACCOUNT}.dkr.ecr.{REGION}.amazonaws.com/parallelizor-worker"
TAG = "cubeful-20261210"
IMAGE_TAGGED = f"{REPO}:{TAG}"


def build_and_push() -> dict:
    load_aws_creds_if_needed()
    import boto3

    ecr = boto3.client("ecr", region_name=REGION)
    ecs = boto3.client("ecs", region_name=REGION)
    batch = boto3.client("batch", region_name=REGION)

    print(f"[1/4] Building Docker image {IMAGE_TAGGED} from worktree ...", flush=True)
    t0 = time.perf_counter()
    subprocess.run(
        [
            "docker", "build",
            "--platform", "linux/amd64",
            "-f", str(WORKTREE_ROOT / "Dockerfile.parallelizor"),
            "-t", IMAGE_TAGGED,
            str(WORKTREE_ROOT),
        ],
        check=True,
    )
    print(f"      Built in {time.perf_counter() - t0:.1f}s", flush=True)

    print("[2/4] Authenticating Docker to ECR and pushing ...", flush=True)
    auth = ecr.get_authorization_token()["authorizationData"][0]
    token = base64.b64decode(auth["authorizationToken"]).decode("utf-8")
    user, password = token.split(":", 1)
    endpoint = auth["proxyEndpoint"]
    subprocess.run(
        ["docker", "login", "--username", user, "--password-stdin", endpoint],
        input=password.encode("utf-8"),
        check=True,
    )
    t1 = time.perf_counter()
    subprocess.run(["docker", "push", IMAGE_TAGGED], check=True)
    print(f"      Pushed in {time.perf_counter() - t1:.1f}s", flush=True)

    img_desc = ecr.describe_images(
        repositoryName="parallelizor-worker",
        imageIds=[{"imageTag": TAG}],
    )["imageDetails"][0]
    digest = img_desc["imageDigest"]
    pinned_image = f"{REPO}@{digest}"
    print(f"      Digest: {pinned_image}", flush=True)

    print("[3/4] Registering ECS task definition & Batch job definition ...", flush=True)
    base_td = ecs.describe_task_definition(taskDefinition="parallelizor-worker:1")["taskDefinition"]
    cdefs = base_td["containerDefinitions"]
    cdefs[0]["image"] = pinned_image
    reg_kwargs = {
        "family": base_td["family"],
        "containerDefinitions": cdefs,
        "requiresCompatibilities": base_td.get("requiresCompatibilities", ["FARGATE"]),
        "networkMode": base_td.get("networkMode", "awsvpc"),
        "cpu": base_td.get("cpu", "4096"),
        "memory": base_td.get("memory", "8192"),
    }
    for opt_key in ("taskRoleArn", "executionRoleArn", "ephemeralStorage", "runtimePlatform"):
        if base_td.get(opt_key):
            reg_kwargs[opt_key] = base_td[opt_key]
    new_td = ecs.register_task_definition(**reg_kwargs)["taskDefinition"]
    ecs_td_ref = f"{new_td['family']}:{new_td['revision']}"

    base_jd = batch.describe_job_definitions(
        jobDefinitions=["parallelizor-worker-batch:1"]
    )["jobDefinitions"][0]
    cprops = dict(base_jd["containerProperties"])
    cprops["image"] = pinned_image
    jd_kwargs = {
        "jobDefinitionName": base_jd["jobDefinitionName"],
        "type": base_jd["type"],
        "containerProperties": cprops,
        "platformCapabilities": base_jd.get("platformCapabilities", ["EC2"]),
    }
    if base_jd.get("retryStrategy"):
        jd_kwargs["retryStrategy"] = base_jd["retryStrategy"]
    if base_jd.get("timeout"):
        jd_kwargs["timeout"] = base_jd["timeout"]
    new_jd = batch.register_job_definition(**jd_kwargs)
    batch_jd_ref = f"{new_jd['jobDefinitionName']}:{new_jd['revision']}"

    receipt = {
        "tag": TAG,
        "pinned_image": pinned_image,
        "digest": digest,
        "ecs_task_definition": ecs_td_ref,
        "batch_job_definition": batch_jd_ref,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    out_path = ARTIFACTS_DIR / "aws_worker_image.json"
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"      Saved receipt -> {out_path}", flush=True)
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


def _pilot_fn(task_idx: int) -> dict:
    import os
    import platform
    import time
    from pathlib import Path

    t0 = time.perf_counter()
    import bgbot_cpp as cpp
    from bgsage.analyzer import BgBotAnalyzer
    from bgsage.weights import WeightConfig

    cpp.set_analytic_long_met(True)
    has_long_met = bool(cpp.get_analytic_long_met()) and abs(float(cpp.get_met(28, 26, False)) - 0.5) > 1e-4

    start_board = [
        0,
        2, 0, 0, 0, 0, -5,
        0, -3, 0, 0, 0, 5,
        -5, 0, 0, 0, 3, 0,
        5, 0, 0, 0, 0, -2,
        0,
    ]
    w = WeightConfig.from_model("stage12")
    a_ply = BgBotAnalyzer(weights=w, eval_level="2ply", parallel_threads=4)
    c2 = a_ply.cube_action(start_board, cube_value=1, cube_owner="centered", away1=3, away2=4)
    c2_long = a_ply.cube_action(start_board, cube_value=1, cube_owner="centered", away1=28, away2=28)

    a_ro = BgBotAnalyzer(
        weights=w,
        eval_level="rollout",
        n_trials=36,
        truncation_depth=0,
        decision_ply=2,
        late_ply=2,
        ultra_late_threshold=9999,
        parallel_threads=4,
    )
    rp = a_ro.record_paths(
        start_board,
        cube_value=1,
        cube_owner="centered",
        away1=3,
        away2=4,
    )
    elapsed = time.perf_counter() - t0
    return {
        "task_idx": task_idx,
        "host": platform.node(),
        "nproc": os.cpu_count(),
        "analytic_long_met": has_long_met,
        "has_direct_cubeful": hasattr(cpp, "DirectCubefulEngine"),
        "c2_3a4a": [round(float(c2.equity_nd), 5), round(float(c2.equity_dt), 5)],
        "c2_28a28a": [round(float(c2_long.equity_nd), 5), round(float(c2_long.equity_dt), 5)],
        "rp_n_trials": int(rp["n_trials"]),
        "rp_end_kinds": {int(k): int((rp["end_kind"] == k).sum()) for k in (1, 2, 3)},
        "rp_raw_mean": round(float(rp["raw"].mean()), 5),
        "elapsed_s": round(elapsed, 3),
    }


def run_pilot_check(receipt: dict) -> None:
    load_aws_creds_if_needed()
    sys.path.insert(0, str(WORKTREE_ROOT))
    import boto3
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    from parallelizor import Parallelizor

    print(f"[4/4] Running 2-worker Fargate Spot pilot with {receipt['ecs_task_definition']} ...", flush=True)
    t0 = time.perf_counter()
    p = Parallelizor(
        max_workers=2,
        vcpu=4,
        memory_gb=8,
        timeout=180,
        poll_interval=4,
        linger_s=6,
        task_definition=receipt["ecs_task_definition"],
        run_label="cubeful-pilot",
        backend="fargate",
    )
    results = p.run(_pilot_fn, [(0,), (1,)])
    wall = time.perf_counter() - t0

    # Verify 0 running tasks after teardown
    time.sleep(3)
    ecs = boto3.client("ecs", region_name=REGION)
    running = ecs.list_tasks(
        cluster="sage", family="parallelizor-worker", desiredStatus="RUNNING"
    )["taskArns"]

    summary = {
        "pilot_wall_clock_s": round(wall, 2),
        "post_run_running_ecs_tasks": len(running),
        "results": [
            {"index": r.index, "success": r.success, "value": r.value, "error": r.error}
            for r in results
        ],
    }
    (ARTIFACTS_DIR / "aws_pilot_receipt.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2), flush=True)
    if any(not r.success for r in results):
        raise RuntimeError("Pilot task failed!")


if __name__ == "__main__":
    rec = build_and_push()
    run_pilot_check(rec)
