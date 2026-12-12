"""Build, push, register, and pilot-verify isolated cubeful-20261212 worker image with DCFN v6.2."""
from __future__ import annotations

import base64
import json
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
TAG = "cubeful-20261212"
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
    out_path = ARTIFACTS_DIR / "aws_worker_image_v62.json"
    out_path.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(f"      Saved receipt -> {out_path}", flush=True)
    print(json.dumps(receipt, indent=2), flush=True)
    return receipt


if __name__ == "__main__":
    build_and_push()
