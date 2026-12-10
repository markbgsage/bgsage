"""Step 1: Inspect live AWS Parallelizor state and run a 2-worker pilot check.

Checks:
1. ECR parallelizor-worker image tags & push timestamps.
2. ECS cluster 'sage' task definitions & active parallelizor-worker tasks.
3. AWS Batch 'parallelizor-batch-queue' & 'parallelizor-batch-spot' state.
4. Optional --pilot flag: runs a 2-task, 2-worker Fargate Spot check via
   Parallelizor to verify what models & APIs exist inside the live worker image
   and confirm clean 0-worker post-run teardown.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

WORKTREE_ROOT = Path(__file__).resolve().parents[3]
MAIN_CREDS_ENV = Path(r"C:\Users\mghig\Dropbox\agents\bgbot\aws_credentials.env")


def load_aws_creds_if_needed() -> None:
    if os.environ.get("AWS_ACCESS_KEY_ID") and os.environ.get("AWS_SECRET_ACCESS_KEY"):
        return
    if MAIN_CREDS_ENV.exists():
        for line in MAIN_CREDS_ENV.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and v and k not in os.environ:
                os.environ[k] = v


def inspect_aws() -> dict:
    load_aws_creds_if_needed()
    import boto3

    region = "us-east-1"
    sts = boto3.client("sts", region_name=region)
    ecr = boto3.client("ecr", region_name=region)
    ecs = boto3.client("ecs", region_name=region)
    batch = boto3.client("batch", region_name=region)

    ident = sts.get_caller_identity()

    # 1. ECR parallelizor-worker images
    imgs = ecr.describe_images(repositoryName="parallelizor-worker")["imageDetails"]
    imgs_sorted = sorted(
        imgs,
        key=lambda x: x.get("imagePushedAt").timestamp() if x.get("imagePushedAt") else 0.0,
        reverse=True,
    )
    ecr_summary = []
    for im in imgs_sorted[:8]:
        ecr_summary.append({
            "tags": im.get("imageTags", []),
            "digest": im.get("imageDigest", ""),
            "pushed_at": str(im.get("imagePushedAt", "")),
            "size_mb": round(im.get("imageSizeInBytes", 0) / (1024 * 1024), 1),
        })

    # 2. ECS task definitions & running tasks for parallelizor-worker
    tdefs = ecs.list_task_definitions(
        familyPrefix="parallelizor-worker", sort="DESC", maxResults=5
    )["taskDefinitionArns"]
    tdef_details = []
    for arn in tdefs:
        td = ecs.describe_task_definition(taskDefinition=arn)["taskDefinition"]
        c0 = td["containerDefinitions"][0]
        tdef_details.append({
            "revision": f"{td['family']}:{td['revision']}",
            "image": c0["image"],
            "cpu": td.get("cpu"),
            "memory": td.get("memory"),
            "registered_at": str(td.get("registeredAt", "")),
        })

    running_ecs = ecs.list_tasks(
        cluster="sage", family="parallelizor-worker", desiredStatus="RUNNING"
    )["taskArns"]

    # 3. Batch compute env & job queue
    ce_resp = batch.describe_compute_environments(
        computeEnvironments=["parallelizor-batch-spot"]
    )["computeEnvironments"]
    ce_info = {}
    if ce_resp:
        ce0 = ce_resp[0]
        cr = ce0.get("computeResources", {})
        ce_info = {
            "name": ce0["computeEnvironmentName"],
            "state": ce0["state"],
            "status": ce0["status"],
            "minvCpus": cr.get("minvCpus"),
            "desiredvCpus": cr.get("desiredvCpus"),
            "maxvCpus": cr.get("maxvCpus"),
            "instanceTypes": cr.get("instanceTypes"),
        }

    batch_jobs = {}
    for st in ("SUBMITTED", "PENDING", "RUNNABLE", "STARTING", "RUNNING"):
        jlist = batch.list_jobs(jobQueue="parallelizor-batch-queue", jobStatus=st)["jobSummaryList"]
        batch_jobs[st] = len(jlist)

    bdefs = batch.describe_job_definitions(
        jobDefinitionName="parallelizor-worker-batch", status="ACTIVE"
    )["jobDefinitions"]
    bdefs_sorted = sorted(bdefs, key=lambda d: d["revision"], reverse=True)[:5]
    bdef_details = [
        {
            "revision": f"{d['jobDefinitionName']}:{d['revision']}",
            "image": d["containerProperties"]["image"],
        }
        for d in bdefs_sorted
    ]

    info = {
        "account": ident["Account"],
        "arn": ident["Arn"],
        "ecr_recent_images": ecr_summary,
        "ecs_task_definitions": tdef_details,
        "ecs_running_parallelizor_tasks": len(running_ecs),
        "batch_compute_env": ce_info,
        "batch_queue_counts": batch_jobs,
        "batch_job_definitions": bdef_details,
    }
    print(json.dumps(info, indent=2))
    return info


def _pilot_worker_probe(task_idx: int) -> dict:
    """Runs inside the AWS Parallelizor worker container."""
    import os
    import platform
    import time
    from pathlib import Path

    t0 = time.perf_counter()
    import bgbot_cpp as cpp
    from bgsage.analyzer import BgBotAnalyzer
    from bgsage.weights import _models_dir

    mdir = Path(_models_dir())
    model_files = sorted(p.name for p in mdir.glob("*")) if mdir.exists() else []
    has_stage12 = any("stage12" in m for m in model_files)
    model_name = "stage12" if has_stage12 else "stage11r"

    start_board = [
        0,
        2, 0, 0, 0, 0, -5,
        0, -3, 0, 0, 0, 5,
        -5, 0, 0, 0, 3, 0,
        5, 0, 0, 0, 0, -2,
        0,
    ]
    t_init = time.perf_counter()
    with_record_paths = hasattr(BgBotAnalyzer, "record_paths")
    analyzer = BgBotAnalyzer(model=model_name, parallel_threads=4)
    t_loaded = time.perf_counter()

    # Test 2P & 3P cube_action
    c2 = analyzer.cube_action(start_board, level="2P", score=(3, 4), cube_value=1, cube_owner=0)
    c3 = analyzer.cube_action(start_board, level="3P", score=(3, 4), cube_value=1, cube_owner=0)
    t_ply = time.perf_counter()

    rp_summary = None
    if with_record_paths:
        ro_analyzer = BgBotAnalyzer(
            model=model_name,
            eval_level="rollout",
            rollout_trials=36,
            rollout_truncation=0,
            parallel_threads=4,
        )
        rp = ro_analyzer.record_paths(
            start_board,
            cube_value=1,
            cube_owner="centered",
            away1=3,
            away2=4,
        )
        rp_summary = {
            "keys": sorted(list(rp.keys())),
            "n_trials": int(rp.get("n_trials", -1)),
            "end_kind_counts": {
                int(k): int((rp["end_kind"] == k).sum()) for k in (1, 2, 3)
            },
            "raw_mean": round(float(rp["raw"].mean()), 5),
        }
    t_rp = time.perf_counter()

    cpu_model = ""
    if Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if "model name" in line:
                cpu_model = line.split(":", 1)[1].strip()
                break

    return {
        "task_idx": task_idx,
        "hostname": platform.node(),
        "machine": platform.machine(),
        "cpu_model": cpu_model,
        "nproc": os.cpu_count(),
        "models_dir": str(mdir),
        "model_files": model_files,
        "selected_model": model_name,
        "cpp_attrs": [
            a for a in ("create_rollout", "BatchEvaluator", "HybridFunnelStrategy", "BearoffDB")
            if hasattr(cpp, a)
        ],
        "has_record_paths": with_record_paths,
        "c2_nd_dt": [round(float(c2.equity_nd), 5), round(float(c2.equity_dt), 5)],
        "c3_nd_dt": [round(float(c3.equity_nd), 5), round(float(c3.equity_dt), 5)],
        "rp_summary": rp_summary,
        "timings_s": {
            "import": round(t_init - t0, 3),
            "load": round(t_loaded - t_init, 3),
            "ply_2p_3p": round(t_ply - t_loaded, 3),
            "record_paths_36": round(t_rp - t_ply, 3),
        },
    }


def run_pilot(backend: str = "fargate") -> None:
    load_aws_creds_if_needed()
    sys.path.insert(0, str(WORKTREE_ROOT))
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    from parallelizor import Parallelizor

    t0 = time.perf_counter()
    p = Parallelizor(
        max_workers=2,
        vcpu=4,
        memory_gb=8,
        timeout=180,
        poll_interval=4,
        linger_s=8,
        run_label="cubeful-pilot",
        backend=backend,
    )
    results = p.run(_pilot_worker_probe, [(0,), (1,)])
    elapsed = time.perf_counter() - t0
    out = {
        "backend": backend,
        "wall_clock_s": round(elapsed, 2),
        "results": [
            {"index": r.index, "success": r.success, "value": r.value, "error": r.error}
            for r in results
        ],
    }
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--backend", default="fargate", choices=["fargate", "batch"])
    args = ap.parse_args()
    inspect_aws()
    if args.pilot:
        run_pilot(args.backend)
