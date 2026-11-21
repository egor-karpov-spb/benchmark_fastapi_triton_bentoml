import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import uuid
from datetime import UTC, datetime
from pathlib import Path

from benchmark.artifacts import read_json, write_json
from benchmark.layouts import LAYOUTS, describe_layout, render_override
from benchmark.summary import make_summary, write_table
from common.configurations import CONFIGURATIONS

ROOT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser(description="Run one local Compose workload probe")
    parser.add_argument("configuration", choices=CONFIGURATIONS)
    parser.add_argument("--rate", type=float, required=True)
    parser.add_argument("--duration", type=float, default=6)
    parser.add_argument("--warmup", type=float, default=0)
    parser.add_argument("--deadline", type=float, default=2)
    parser.add_argument("--in-flight", type=int, default=256)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--repetition", type=int, default=1)
    parser.add_argument("--experiment-id", default="harness-probe")
    parser.add_argument("--kind", choices=("probe", "pilot"), default="probe")
    parser.add_argument("--layout", choices=LAYOUTS)
    parser.add_argument("--batch-size", type=int, choices=(4, 8))
    parser.add_argument("--batch-latency", type=int)
    parser.add_argument("--latency-target", type=float, default=200)
    parser.add_argument("--client-cpus", type=int, choices=(2, 3), default=2)
    parser.add_argument("--expect-unavailable", action="store_true")
    parser.add_argument("--docker", type=Path)
    args = parser.parse_args()
    if (
        any(not math.isfinite(value) or value <= 0
            for value in (args.rate, args.duration, args.deadline, args.latency_target))
        or not math.isfinite(args.warmup) or args.warmup < 0
        or args.in_flight < 1 or args.repetition < 1 or args.rate > 1e9
        or round(args.duration * 1e9) == 0 or round(args.deadline * 1e9) == 0
    ):
        parser.error("provide positive rate, duration, deadline, in-flight and repetition with nanosecond resolution")
    return args


def docker_path(explicit):
    if explicit:
        return explicit.resolve(strict=True)
    on_path = shutil.which("docker.exe" if os.name == "nt" else "docker")
    if on_path:
        return Path(on_path)
    if "LOCALAPPDATA" in os.environ:
        desktop = Path(os.environ["LOCALAPPDATA"]) / "Programs/DockerDesktop/resources/bin/docker.exe"
        if desktop.is_file():
            return desktop
    raise RuntimeError("Docker CLI not found on PATH. Pass --docker with the executable path.")


def run(args):
    docker = docker_path(args.docker)
    env = os.environ | {"PATH": str(docker.parent) + os.pathsep + os.environ["PATH"]}
    profiles = ["compose", "--profile", "batching", "--profile", "measurement", "--profile", "checks"]

    def call(*parts, **kwargs):
        return subprocess.run([str(docker), *parts], cwd=ROOT, env=env, check=True, **kwargs)

    def output(*parts):
        return call(*parts, stdout=subprocess.PIPE, text=True, encoding="utf-8").stdout.strip()

    def git(*parts):
        return subprocess.check_output(["git", *parts], cwd=ROOT, text=True, encoding="utf-8").strip()

    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:10]
    directory = ROOT / "results" / args.kind / run_id
    service, backend, _ = CONFIGURATIONS[args.configuration]
    runtime = describe_layout(args.configuration, args.layout, args.batch_size, args.batch_latency)
    model_info = read_json(ROOT / "artifacts/model/resnet18.json")
    manifest = {
        "run_id": run_id,
        "kind": args.kind,
        "experiment_id": args.experiment_id,
        "configuration": args.configuration,
        "repetition": args.repetition,
        "prepared_utc": datetime.now(UTC).isoformat(),
        "git_revision": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain")),
        "compose_sha256": hashlib.sha256((ROOT / "compose.yaml").read_bytes()).hexdigest(),
        "frozen_manifest_sha256": None,
        "model_sha256": model_info["sha256"],
        "docker_engine": output("version", "--format", "{{.Server.Version}}"),
        "docker_compose": output("compose", "version", "--short"),
        "loadgen_image": output("image", "inspect", "--format", "{{.Id}}", "serving-benchmark-loadgen:latest"),
        "expect_unavailable": args.expect_unavailable,
        "runtime": runtime,
        "settings": {
            "rate": args.rate, "duration_s": args.duration, "warmup_s": args.warmup,
            "deadline_s": args.deadline, "in_flight": args.in_flight, "seed": args.seed,
            "validation_fraction": 0.01, "latency_target_ms": args.latency_target, "max_failure_fraction": 0.01,
            "client_cpus": args.client_cpus,
        },
    }
    directory.mkdir(parents=True, exist_ok=False)
    print(f"Run {run_id} result path: {directory}", flush=True)
    if args.layout or args.batch_size or args.batch_latency or args.client_cpus != 2:
        override_path = directory / "compose.override.json"
        write_json(override_path, render_override(ROOT, directory, service, backend, runtime, args.client_cpus))
        manifest["override_sha256"] = hashlib.sha256(override_path.read_bytes()).hexdigest()
        model_config = directory / "triton_config.pbtxt"
        if model_config.is_file():
            manifest["triton_config_sha256"] = hashlib.sha256(model_config.read_bytes()).hexdigest()
        profiles[1:1] = ["-f", "compose.yaml", "-f", str(override_path)]
    write_json(directory / "manifest.json", manifest)
    errors = []
    sampler = None
    service_started = False
    service_id = None
    service_image = None
    mounted_hash = None
    service_exit = None
    name = f"benchmark-probe-{run_id.lower()}"
    with (
        (directory / "client.log").open("xb") as client_log,
        (directory / "service.log").open("xb") as service_log,
        (directory / "resources_service.jsonl").open("xb") as resources_log,
        (directory / "collector.log").open("xb") as collector_log,
    ):
        try:
            running = output(*profiles, "ps", "--status", "running", "--services")
            if running:
                raise RuntimeError(f"Existing benchmark containers are running: {running}")
            if not args.expect_unavailable:
                service_started = True
                call(*profiles, "up", "-d", "--no-build", "--pull", "never", "--force-recreate", service)
                service_id = output(*profiles, "ps", "-q", service)
                service_image = output("inspect", "--format", "{{.Image}}", service_id)
                model_mount = "/models/resnet18/1/model.onnx" if service.startswith("triton") else "/model/resnet18.onnx"
                mounted_hash = output(*profiles, "exec", "-T", service, "sha256sum", model_mount).split()[0]
                if mounted_hash != manifest["model_sha256"]:
                    raise ValueError("Mounted model SHA-256 differs from the prepared model")
                sampler = subprocess.Popen(
                    [str(docker), *profiles, "exec", "-T", service, "python3", "-u", "-"],
                    cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=resources_log, stderr=collector_log,
                )
                with sampler.stdin as source:
                    source.write((ROOT / "benchmark/telemetry.py").read_bytes())
            deadline = args.duration + args.warmup + 3 * args.deadline + 180
            call(*profiles, "run", "--rm", "--no-deps", "--pull", "never", "-T", "--name", name,
                 "loadgen", f"/results/{args.kind}/{run_id}", stdout=client_log, stderr=subprocess.STDOUT,
                 timeout=deadline)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
            errors.append(f"{type(error).__name__}: {error}")
            if isinstance(error, subprocess.TimeoutExpired):
                try:
                    call("container", "rm", "-f", name, stdout=client_log, stderr=subprocess.STDOUT)
                except subprocess.CalledProcessError:
                    errors.append("Timed-out client could not be removed")
        finally:
            if service_started:
                try:
                    call(*profiles, "stop", service)
                    call(*profiles, "logs", "--no-color", service, stdout=service_log, stderr=subprocess.STDOUT)
                    if service_id:
                        service_exit = json.loads(output("inspect", "--format", "{{json .State}}", service_id))
                except subprocess.CalledProcessError as error:
                    errors.append(f"Service cleanup or logging failed: {error}")
            if sampler is not None:
                try:
                    sampler.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    sampler.kill()
                    sampler.wait()

    if service_id and backend != "triton" and args.layout:
        logs = (directory / "service.log").read_text(encoding="utf-8", errors="replace")
        loads = [
            line for line in logs.splitlines()
            if "Loaded resnet18.onnx" in line and f"intra_op={runtime['intra_op_threads']}" in line
        ]
        if len(loads) != runtime["replicas"]:
            errors.append(f"Expected {runtime['replicas']} model loads with selected threads, observed {len(loads)}")

    write_json(directory / "runner_status.json", {
        "errors": errors,
        "service_container_id": service_id,
        "service_image": service_image,
        "mounted_model_sha256": mounted_hash,
        "service_exit": service_exit,
        "manifest_sha256": hashlib.sha256((directory / "manifest.json").read_bytes()).hexdigest(),
    })
    summary = make_summary(directory)
    write_table(directory / "summary.csv", summary)
    print((directory / "summary.csv").read_text(encoding="utf-8"), end="", flush=True)
    return directory, summary, errors


if __name__ == "__main__":
    _, _, errors = run(parse_args())
    if errors:
        raise SystemExit("The run did not complete normally. See runner_status.json and client.log.")
