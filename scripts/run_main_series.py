"""Run or resume the frozen HTTP matrix with one container under test at a time."""

import argparse
import ctypes
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

from benchmark.artifacts import read_json, write_json
from benchmark.layouts import render_override
from benchmark.summary import make_summary, write_table
from common.configurations import CONFIGURATIONS
from scripts.freeze_experiment import DEFAULT, ROOT, docker_path, output, sha, validate

CLIENT = ROOT / "scripts/main_http_client.py"
LABEL = "label=com.docker.compose.project=serving-benchmark"


def now():
    return datetime.now(UTC).isoformat()


def cpu_times():
    if os.name == "nt":
        idle, kernel, user = (ctypes.c_ulonglong() for _ in range(3))
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)):
            raise OSError("GetSystemTimes failed")
        return idle.value, kernel.value + user.value
    values = list(map(int, Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
    return sum(values[3:5]), sum(values)


def cpu_fraction(before, after):
    return 1 - (after[0] - before[0]) / max(1, after[1] - before[1])


def verify_ac():
    if os.name == "nt":
        status = (ctypes.c_ubyte * 12)()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)) or status[0] != 1:
            raise RuntimeError("Windows does not report AC power. Reconnect AC before resuming the series.")


def recover(seconds, baseline, directory):
    start = time.monotonic()
    history = []
    duration = seconds
    ceiling = max(0.35, baseline + 0.15)
    while True:
        before = cpu_times()
        time.sleep(duration)
        busy = cpu_fraction(before, cpu_times())
        elapsed = time.monotonic() - start
        history.append({"elapsed_s": elapsed, "host_cpu_fraction": busy})
        if busy <= ceiling or elapsed >= 120:
            break
        duration = 5
    write_json(directory / "recovery.json", {"elapsed_s": elapsed, "samples": history, "baseline_fraction": baseline,
                                             "cpu_ceiling_fraction": ceiling, "passed": busy <= ceiling})
    return busy <= ceiling


@contextmanager
def exclusive_lock(path):
    with path.open("a+b") as lock:
        lock.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            yield


class Docker:
    def __init__(self, executable):
        self.executable = docker_path(executable)
        self.env = os.environ | {"PATH": str(self.executable.parent) + os.pathsep + os.environ["PATH"]}

    def call(self, *parts, **kwargs):
        return subprocess.run([str(self.executable), *parts], cwd=ROOT, env=self.env, check=True, **kwargs)

    def output(self, *parts):
        return output(str(self.executable), *parts, env=self.env)

    def idle(self):
        for label in (LABEL, "label=org.serving-benchmark.ort-direct"):
            if self.output("ps", "-q", "--filter", label):
                raise RuntimeError("Another benchmark container is still running")


def verify_observed(directory, frozen, backend):
    path = directory / "measurement.json"
    if not path.is_file():
        return []
    observed = read_json(path)
    transport = observed["transport"]
    manifest = read_json(directory / "manifest.json")
    settings = manifest["settings"]
    checks = frozen["checksums"]
    expected = {
        "target_url": frozen["transport"]["targets"][manifest["configuration"]],
        "versions": frozen["versions"]["loadgen"],
        "inputs_sha256": checks["artifacts/corpus/inputs.npy"],
        "reference_sha256": checks["artifacts/corpus/reference_logits.npy"],
        "duration_ns": settings["duration_s"] * 1_000_000_000,
    }
    errors = [f"Observed {key} differs from the main-series setting" for key, value in expected.items()
              if observed.get(key) != value]
    if (transport["http"], transport["encoding"], transport["pool_connections"], transport["keepalive_connections"],
            transport["keepalive_expiry_s"], transport["body_bytes_by_corpus_id"]) != (
        "1.1", "JSON", settings["in_flight"], settings["in_flight"], settings["pool_keepalive_expiry_s"],
        frozen["transport"]["request_body_bytes_by_corpus_id"][backend],
    ):
        errors.append("Observed HTTP transport differs from the frozen settings")
    return errors


def run_trial(docker, frozen, campaign, trial, directory, digest, baseline):
    configuration = trial["configuration"]
    service, backend, _ = CONFIGURATIONS[configuration]
    runtime = frozen["modes"][configuration]
    rules = frozen["rules"]
    timing = rules["timing"]
    checks = frozen["checksums"]
    run_id = directory.name
    client_name = f"benchmark-main-{run_id}"
    manifest_file = directory / "manifest.json"
    write_json(manifest_file, {
        "run_id": run_id, "kind": campaign["kind"], "experiment_id": campaign["experiment"],
        "configuration": configuration, "cell": trial["cell"], "repetition": trial["repetition"],
        "prepared_utc": now(), "git_revision": output("git", "rev-parse", "HEAD"),
        "model_sha256": checks["artifacts/model/resnet18.onnx"],
        "inputs_sha256": checks["artifacts/corpus/inputs.npy"],
        "reference_sha256": checks["artifacts/corpus/reference_logits.npy"],
        "frozen_manifest_sha256": digest, "client_script_sha256": sha(CLIENT), "runtime": runtime,
        "loadgen_image": frozen["images"]["loadgen"]["id"], "timing": timing,
        "settings": {"rate": trial["rate"], "duration_s": trial["duration_s"], "seed": trial["seed"],
                     "deadline_s": rules["workload"]["deadline_s"], "in_flight": rules["workload"]["in_flight"],
                     "pool_keepalive_expiry_s": rules["workload"]["pool_keepalive_expiry_s"],
                     "validation_fraction": rules["workload"]["validation_fraction"],
                     "latency_target_ms": rules["slo"]["p95_success_ms"],
                     "max_failure_fraction": rules["slo"]["max_failure_fraction"],
                     "client_cpus": frozen["resources"]["client_cpu"]},
    })
    override = render_override(ROOT, directory, service, backend, runtime, frozen["resources"]["client_cpu"])
    override["services"]["loadgen"].update({
        "image": frozen["images"]["loadgen"]["id"],
        "entrypoint": ["python", "-m", "main_http_client"],
        "volumes": [{"type": "bind", "source": CLIENT.as_posix(), "target": "/app/main_http_client.py",
                     "read_only": True, "bind": {"create_host_path": False}}],
    })
    override_path = directory / "compose.override.json"
    write_json(override_path, override)
    compose = ("compose", "-f", "compose.yaml", "-f", str(override_path), "--profile", "batching",
               "--profile", "measurement")
    errors = []
    service_id = image_id = mounted_model = before_stop = exit_state = sampler = None
    with ((directory / "client.log").open("xb") as client_log,
          (directory / "service.log").open("xb") as service_log,
          (directory / "resources_service.jsonl").open("xb") as resources,
          (directory / "collector.log").open("xb") as collector_log):
        try:
            docker.call(*compose, "up", "-d", "--no-build", "--pull", "never", "--force-recreate", service,
                        stdout=service_log, stderr=subprocess.STDOUT)
            service_id = docker.output(*compose, "ps", "-aq", service)
            image_id = docker.output("inspect", "--format", "{{.Image}}", service_id)
            if image_id != frozen["images"][backend]["id"]:
                raise ValueError("Selected service image differs from the frozen image")
            model = "/models/resnet18/1/model.onnx" if backend == "triton" else "/model/resnet18.onnx"
            mounted_model = docker.output(*compose, "exec", "-T", service, "sha256sum", model).split()[0]
            if mounted_model != checks["artifacts/model/resnet18.onnx"]:
                raise ValueError("Mounted model differs from the frozen model")
            sampler = subprocess.Popen([str(docker.executable), *compose, "exec", "-T", service, "python3", "-u", "-"],
                                       cwd=ROOT, env=docker.env, stdin=subprocess.PIPE,
                                       stdout=resources, stderr=collector_log)
            with sampler.stdin as stream:
                stream.write((ROOT / "benchmark/telemetry.py").read_bytes())
            timeout = timing["readiness_s"] + timing["warmup_max_s"] + trial["duration_s"] + 120
            docker.call(*compose, "run", "--rm", "--no-deps", "--pull", "never", "-T", "--name", client_name,
                        "loadgen", "/" + directory.relative_to(ROOT).as_posix(), timeout=timeout,
                        stdout=client_log, stderr=subprocess.STDOUT)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            errors.append(f"{type(error).__name__}: {error}")
            if isinstance(error, subprocess.TimeoutExpired):
                try:
                    if docker.output("ps", "-aq", "--filter", f"name=^/{client_name}$"):
                        docker.call("container", "rm", "-f", client_name, stdout=client_log, stderr=subprocess.STDOUT)
                except subprocess.SubprocessError as cleanup_error:
                    errors.append(f"Timed-out client cleanup failed: {cleanup_error}")
        finally:
            try:
                if service_id:
                    before_stop = json.loads(docker.output("inspect", "--format", "{{json .State}}", service_id))
                docker.call(*compose, "stop", service, stdout=service_log, stderr=subprocess.STDOUT)
                docker.call(*compose, "logs", "--no-color", service, stdout=service_log, stderr=subprocess.STDOUT)
                if service_id:
                    exit_state = json.loads(docker.output("inspect", "--format", "{{json .State}}", service_id))
            except subprocess.SubprocessError as error:
                errors.append(f"Container shutdown verification failed: {error}")
            if sampler is not None:
                try:
                    sampler.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    sampler.kill()
                    sampler.wait()

    if exit_state is None or exit_state["Status"] != "exited":
        errors.append("Service container exit was not verified")
    if service_id and backend != "triton" and before_stop and before_stop["Running"]:
        log = (directory / "service.log").read_text(encoding="utf-8", errors="replace")
        loads = re.findall(rf"Loaded resnet18\.onnx .*intra_op={runtime['intra_op_threads']}\b", log)
        if len(loads) != runtime["replicas"]:
            errors.append(f"Expected {runtime['replicas']} model loads, observed {len(loads)}")
    errors.extend(verify_observed(directory, frozen, backend))
    write_json(directory / "runner_status.json", {
        "errors": errors, "service_container_id": service_id, "service_image": image_id,
        "mounted_model_sha256": mounted_model, "service_before_stop": before_stop, "service_exit": exit_state,
        "manifest_sha256": sha(manifest_file),
    })
    summary = make_summary(directory)
    write_table(directory / "summary.csv", summary)
    crashed = before_stop and (before_stop["OOMKilled"] or
                               (before_stop["Status"] == "exited" and before_stop["ExitCode"] != 0))
    if crashed:
        outcome = "service_crash"
    elif summary["validity"]["passed"]:
        outcome = "measured"
    else:
        outcome = "invalid"
    reasons = summary["validity"]["reasons"]
    retry = outcome == "invalid" and not errors and bool(reasons) and all(
        "dispatch lag" in reason or "submission differs" in reason or "sampling gap" in reason
        or "missing measurement boundary" in reason for reason in reasons
    )
    docker.idle()
    recovered = recover(timing["recovery_min_s"], baseline, directory)
    write_json(directory / "disposition.json", {
        "completed_utc": now(), "outcome": outcome, "slo_passed": summary["slo"]["passed"],
        "reasons": reasons, "retryable": retry, "recovered": recovered,
        "disk_free_bytes": shutil.disk_usage(directory).free,
    })
    return read_json(directory / "disposition.json")


def previous_attempts(directory):
    return sorted(directory.glob("attempt-*"))


def disposition(directory):
    path = directory / "disposition.json"
    return read_json(path) if path.is_file() else {"outcome": "interrupted", "retryable": True}


def main(args):
    frozen = read_json(DEFAULT)
    digest = sha(DEFAULT)
    if digest != DEFAULT.with_suffix(".sha256").read_text(encoding="ascii").split()[0]:
        raise ValueError("Frozen manifest checksum changed")
    validate(frozen, args.docker)
    docker = Docker(args.docker)
    verify_ac()
    base = ROOT / "results/main"
    name = args.name or (frozen["experiment"] + ("-smoke" if args.smoke else ""))
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", name):
        raise ValueError("Choose a simple campaign name")
    root = base / name
    root.mkdir(parents=True, exist_ok=True)
    order = [{**trial, "cell": cell} for cell, trial in enumerate(frozen["order"], start=1)]
    if args.smoke:
        order = [{**order[0], "duration_s": 15}]
    campaign = {"experiment": name, "kind": "main-smoke" if args.smoke else "main",
                "frozen_sha256": digest, "runner_sha256": sha(Path(__file__)), "client_sha256": sha(CLIENT),
                "order": order}
    with exclusive_lock(base / ".main.lock"):
        docker.idle()
        settings_path = root / "campaign.json"
        frozen_snapshot = root / "frozen.json"
        if settings_path.exists():
            if read_json(settings_path) != campaign or sha(frozen_snapshot) != digest:
                raise ValueError("Campaign provenance differs from the saved settings")
        else:
            if not frozen_snapshot.exists():
                with frozen_snapshot.open("xb") as snapshot:
                    snapshot.write(DEFAULT.read_bytes())
            if sha(frozen_snapshot) != digest:
                raise ValueError("Frozen snapshot differs from the selected experiment")
            write_json(settings_path, campaign)

        before = cpu_times()
        time.sleep(3)
        baseline = cpu_fraction(before, cpu_times())
        print(f"{now()} Campaign {root} | {len(order)} cells | idle host CPU {baseline:.1%}", flush=True)
        for pass_number in (1, 2):
            for trial in order:
                cell = trial["cell"]
                cell_dir = root / f"{cell:03d}"
                attempts = previous_attempts(cell_dir)
                states = [disposition(path) for path in attempts]
                if any(state["outcome"] in ("measured", "service_crash") for state in states):
                    continue
                if len(attempts) >= 2 or (states and not states[-1]["retryable"]) or len(attempts) >= pass_number:
                    continue
                verify_ac()
                docker.idle()
                if sha(DEFAULT) != digest or sha(CLIENT) != campaign["client_sha256"]:
                    raise ValueError("Frozen manifest or main client changed during the campaign")
                if shutil.disk_usage(root).free < 10 * 1024**2:
                    raise RuntimeError("Less than 10 MiB remains on the results volume")
                attempt = cell_dir / f"attempt-{len(attempts) + 1:02d}-{uuid.uuid4().hex[:10]}"
                attempt.mkdir(parents=True, exist_ok=False)
                if attempts:
                    write_json(attempt / "retry_of.json", {"attempt": attempts[-1].name, "disposition": states[-1]})
                print(f"{now()} Start {cell}/{len(order)} {trial['configuration']} at {trial['rate']} req/s | {attempt}", flush=True)
                state = run_trial(docker, frozen, campaign, trial, attempt, digest, baseline)
                print(f"{now()} Done {cell}/{len(order)} | {state['outcome']} | SLO {state['slo_passed']}", flush=True)
                if not state["recovered"] or (state["outcome"] == "invalid" and not state["retryable"]):
                    raise RuntimeError(f"Campaign paused after {attempt}. See disposition.json and logs.")
        inventory = [{"cell": trial["cell"], "attempts": [
            {"id": path.name, **disposition(path)} for path in previous_attempts(root / f"{trial['cell']:03d}")
        ]} for trial in order]
        unresolved = [row["cell"] for row in inventory if not any(
            attempt["outcome"] in ("measured", "service_crash") for attempt in row["attempts"])]
        report = root / f"inventory-{uuid.uuid4().hex[:10]}.json"
        write_json(report, {"completed_utc": now(), "unresolved_cells": unresolved, "cells": inventory})
        print(f"{now()} Inventory {report} | unresolved cells {unresolved}", flush=True)
        if unresolved:
            raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--smoke", action="store_true", help="Check the main path with one short diagnostic trial")
    main(parser.parse_args())
