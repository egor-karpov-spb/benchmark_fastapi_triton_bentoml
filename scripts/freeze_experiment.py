"""Seal the measured pilot settings and verify the local environment for the main series."""

import argparse
import hashlib
import json
import math
import os
import random
import re
import subprocess
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from benchmark.artifacts import read_json, read_jsonl
from benchmark.layouts import describe_layout
from common.configurations import CONFIGURATIONS
from scripts.run_pilot import RESULTS, eligible
from scripts.run_probe import ROOT, docker_path

DEFAULT = ROOT / "configs/frozen/resnet18-cpu-json-v1.json"
INPUTS = (
    "artifacts/model/resnet18.onnx", "artifacts/model/resnet18.json",
    "artifacts/corpus/inputs.json", "artifacts/corpus/inputs.npy",
    "artifacts/corpus/reference_logits.npy", "artifacts/corpus/correctness.json",
    "compose.yaml", "services/Dockerfile", "services/triton/config.pbtxt",
    "services/triton/config_batch.pbtxt", "requirements/serving.txt",
    "requirements/fastapi.txt", "requirements/bentoml.txt", "requirements/loadgen.txt",
)
SOURCE = ("compose.yaml", "services", "benchmark", "common", "requirements", "scripts/run_probe.py")
RUN_SEEDS = [202601, 202602, 202603]
ORDER_SEED = 20261121


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def input_sha(path):
    if path.suffix in (".onnx", ".npy"):
        return sha(path)
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def output(*command, env=None):
    return subprocess.check_output(command, cwd=ROOT, text=True, encoding="utf-8", env=env).strip()


def engine(explicit):
    executable = docker_path(explicit)
    env = os.environ | {"PATH": str(executable.parent) + os.pathsep + os.environ["PATH"]}

    def docker(*args):
        return output(str(executable), *args, env=env)

    info = json.loads(docker("info", "--format", "{{json .}}"))
    details = {key: info[key] for key in ("NCPU", "MemTotal", "OSType", "Architecture", "KernelVersion", "CgroupVersion")}
    details["engine"] = docker("version", "--format", "{{.Server.Version}}")
    details["compose"] = docker("compose", "version", "--short")
    return details, docker


def image_refs(docker):
    config = json.loads(docker("compose", "--profile", "batching", "--profile", "measurement",
                               "config", "--format", "json"))
    image_names = {service: config["services"][service].get("image", f"{config['name']}-{service}")
                   for service in ("fastapi", "triton", "bentoml", "loadgen")}
    images = {}
    for role, name in image_names.items():
        info, = json.loads(docker("image", "inspect", name))
        images[role] = {"name": name, "id": info["Id"], "repo_digests": info["RepoDigests"] or []}
    return images


def trial_order(rates):
    generator = random.Random(ORDER_SEED)
    order = []
    for repetition, seed in enumerate(RUN_SEEDS, start=1):
        for rate in rates:
            configurations = list(CONFIGURATIONS)
            generator.shuffle(configurations)
            order.extend({"configuration": name, "rate": rate, "repetition": repetition, "seed": seed,
                          "duration_s": min(600, max(120, math.ceil(1000 / rate)))} for name in configurations)
    return order


def measurement_rules(max_rate):
    return {
        "slo": {"p95_success_ms": 200, "max_failure_fraction": 0.01},
        "workload": {"arrival": "open-loop constant rate", "deadline_s": 2, "validation_fraction": 0.01,
                     "in_flight": max(256, math.ceil(1.2 * max_rate * 2)), "pool_keepalive_expiry_s": 30},
        "timing": {"readiness_s": 120, "warmup_min_s": 30, "warmup_max_s": 90, "warmup_step_s": 10,
                   "warmup_extension_rule": "Extend if the last two 10 s windows differ by over 20% in success throughput or successful p95. Record persistent drift at the maximum.",
                   "measure_min_s": 120, "measure_max_s": 600, "scheduled_target": 1000,
                   "sample_s": 1, "drain_min_s": 2, "recovery_min_s": 15,
                   "recovery_rule": "Verify the previous container exited. Extend recovery while observed load or thermals remain elevated."},
        "generator": {"minimum_submission_fraction": 0.99, "maximum_rate_relative_error": 0.01,
                      "dispatch_p95_floor_ms": 2, "dispatch_p95_interarrival_fraction": 0.10,
                      "client_mean_cpu_limit_fraction": 0.90, "client_peak_memory_limit_fraction": 0.90,
                      "maximum_resource_sample_gap_s": 2.5,
                      "zero_invalid_outcomes": ["client_cap", "generator_error", "prediction_mismatch",
                                                "invalid_response", "oversized_response"]},
        "queue": {"first_vs_final_thirds": True, "tolerance_requests": "max(2, 0.05 * rate * 0.2)",
                  "window_s": 10, "inspect_trajectory": True, "server_backlog_verified": False,
                  "interpretation": "Short-run SLO compliance with a client pending proxy."},
        "accounting": {"cpu": "cgroup v2 usage_usec divided by assigned quota",
                       "memory": "cgroup v2 memory.current, weighted mean and sampled peak",
                       "validate_common_boot_id": True},
    }


def build(session, explicit, phase="common"):
    plans = RESULTS / "plans"
    if re.fullmatch(r"common(?:-cpu3(?:-[0-9]+)?(?:-round[0-9]+)?)?", phase) is None:
        raise ValueError("Use a common-rate phase written by the pilot runner")
    common_path = plans / f"{session}-{phase}.json"
    common = read_json(common_path)
    rates = common["rates"]
    if len(rates) != 6 or rates != sorted(set(rates)) or rates[0] <= 0:
        raise ValueError("Expected six ascending distinct common rates")
    details, docker = engine(explicit)
    images = image_refs(docker)
    modes, body_bytes, response_bytes, targets, evidence = {}, {}, {}, {}, {}
    versions = {}
    source_revisions, client_cpus = set(), set()
    for name, (_, backend, _) in CONFIGURATIONS.items():
        path = plans / f"{session}-{name}.selection.json"
        selection = read_json(path)
        selected = selection["selected"]
        checks = common["checks"][name]
        if sorted(row["rate"] for row in checks) != [rates[0], rates[-1]]:
            raise ValueError(f"Missing or duplicate common-rate endpoints for {name}")
        by_rate = {}
        for row in checks:
            summary = row["summary"]
            if not summary["validity"]["passed"] or row["candidate"] != selected["candidate"]:
                raise ValueError(f"Invalid common-rate check for {name}")
            if row["rate"] == rates[0] and not eligible(summary):
                raise ValueError(f"Light rate missed the target for {name}")
            by_rate[row["rate"]] = summary
        light, highest = by_rate[rates[0]], by_rate[rates[-1]]
        if not eligible(selected["summary"]):
            raise ValueError(f"Missing qualifying pilot evidence for {name}")
        client = highest["resources"]["client"]
        batches = Counter()
        if selection["observed_batches"]:
            for trial in selection["initial"] + selection["revision"]:
                summary = trial["summary"]
                if trial["candidate"] == selected["candidate"] and summary["validity"]["passed"]:
                    batches.update(summary.get("execution_batches") or {})
        total_batches = batches.total()
        evidence[name] = {"selection_sha256": sha(path), "selected_run_id": selected["summary"]["run_id"],
                          "highest_passing_rps": selected["rate"], "common_min_run_id": light["run_id"],
                          "common_max_run_id": highest["run_id"],
                          "common_max_passed": eligible(highest),
                          "common_min_p95_ms": light["request_latency"]["p95_ms"],
                          "common_max_p95_ms": highest["request_latency"]["p95_ms"],
                          "common_max_failure_fraction": highest["failure_fraction"],
                          "common_max_client": {
                              "dispatch_p95_ms": highest["dispatch_lag"]["p95_ms"],
                              "before_headers_p95_ms": highest["before_headers"]["p95_ms"],
                              "submitted_rps": highest["submitted_rps"],
                              "scheduled": highest["scheduled"],
                              "submitted": highest["submitted"],
                              "scheduler_misses": highest["outcomes"].get("scheduler_miss", 0),
                              "client_cap_rejections": highest["outcomes"].get("client_cap", 0),
                              "connection_open_attempts": highest["connection_open_attempts"],
                              "mean_cpu_percent_of_quota": client["mean_cpu_percent_of_quota"],
                              "peak_memory_bytes": client["peak_memory_bytes"],
                          },
                          "first_higher_valid_failure_rps": selection["first_higher_valid_failure"],
                          "native_batch_run_ids": selection["observed_batches"],
                          "native_batch_statistics": {
                              "execution_count_by_size": dict(batches),
                              "mean_batch_size": sum(int(size) * count for size, count in batches.items()) / total_batches,
                              "max_batch_size": max(map(int, batches)),
                              "fraction_larger_than_one": 1 - batches["1"] / total_batches,
                          } if total_batches else None}
        folder = RESULTS / highest["run_id"]
        manifest = read_json(folder / "manifest.json")
        measured = read_json(folder / "measurement.json")
        if manifest["loadgen_image"] != images["loadgen"]["id"] or (
            read_json(folder / "runner_status.json")["service_image"] != images[backend]["id"]
        ):
            raise ValueError(f"Current images are different from the pilot images for {name}")
        if {key: manifest[key] for key in ("docker_engine", "docker_compose")} != {
            "docker_engine": details["engine"], "docker_compose": details["compose"],
        }:
            raise ValueError(f"Docker version changed after the pilot for {name}")
        settings = manifest["settings"]
        if (settings["rate"] != rates[-1] or settings["deadline_s"] != 2
                or settings["in_flight"] != max(256, math.ceil(1.2 * rates[-1] * 2))
                or settings["latency_target_ms"] != 200 or settings["max_failure_fraction"] != 0.01
                or settings["validation_fraction"] != 0.01):
            raise ValueError(f"Common-rate test settings differ for {name}")
        modes[name] = describe_layout(name, **selected["candidate"])
        if manifest["runtime"] != modes[name]:
            raise ValueError(f"Common-rate test used different runtime settings for {name}")
        source_revisions.add(manifest["git_revision"])
        client_cpus.add(settings["client_cpus"])
        body_bytes[backend] = measured["transport"]["body_bytes_by_corpus_id"]
        targets[name] = measured["target_url"]
        versions = measured["versions"]
        for run_id in (highest["run_id"], selected["summary"]["run_id"]):
            sizes = [row["response_body_bytes"] for row in read_jsonl(RESULTS / run_id / "requests.jsonl")
                     if row["outcome"] == "success"]
            if sizes:
                response_bytes.setdefault(backend, []).extend(sizes)
    if len(source_revisions) != 1 or len(client_cpus) != 1 or all(item["common_max_passed"] for item in evidence.values()):
        raise ValueError("Common rate checks need one source revision, one client quota, and observed overload")
    corpus = read_json(ROOT / "artifacts/corpus/correctness.json")
    environment = read_json(ROOT / "artifacts/manifests/environment.json")
    environment["docker"].pop("data_path", None)
    initial_rates = common.get("initial_rates", rates)
    rate_grid_rule = "Round 10%, 25%, 50%, 75%, 100%, and 125% of the largest passing pilot rate."
    if rates != initial_rates:
        rate_grid_rule += " Scale the common grid down after the initial upper rate failed generator validity."
    return {
        "experiment": "resnet18-cpu-json-v1", "protocol_version": 1,
        "created_utc": datetime.now(UTC).isoformat(), "source_commit": source_revisions.pop(),
        "environment": environment, "engine": details, "images": images,
        "resources": {"service_cpu": 4, "service_memory_bytes": 4 * 1024**3, "client_cpu": client_cpus.pop(),
                      "client_memory_bytes": 1024**3},
        "versions": {"fastapi": "0.163.1", "uvicorn": "0.54.0", "bentoml": "1.4.40",
                     "triton_release": "25.10-py3", "onnxruntime": "1.23.1", "loadgen": versions},
        "model": read_json(ROOT / "artifacts/model/resnet18.json"),
        "checksums": {name: input_sha(ROOT / name) for name in INPUTS},
        "transport": {"protocol": "HTTP/1.1", "encoding": "JSON", "network": "Compose project bridge",
                      "targets": targets,
                      "request": {"dtype": "float32", "shape": [1, 3, 224, 224], "tensor": "input",
                                  "fastapi_bentoml": "named nested array", "triton": "native protocol flat data"},
                      "response": {"dtype": "float32", "shape": [1, 1000], "tensor": "logits",
                                   "fastapi_bentoml": "nested array", "triton": "native protocol output envelope"},
                      "request_body_bytes_by_corpus_id": body_bytes,
                      "sampled_success_response_bytes": {
                          backend: {"min": min(sizes), "max": max(sizes), "samples": len(sizes)}
                          for backend, sizes in response_bytes.items()
                      },
                      "pool": "Persistent connections with both pool limits equal to the in-flight cap."},
        "numerical_validation": {"rtol": corpus["rtol"], "atol": corpus["atol"], "items": len(corpus["image_ids"])},
        "modes": modes, "batch_semantics": {"triton": "native dynamic batching queue delay in microseconds",
                                            "bentoml": "native adaptive dispatcher latency parameter in milliseconds"},
        "rates": rates, "repetitions": len(RUN_SEEDS), "order_seed": ORDER_SEED, "order": trial_order(rates),
        "rules": measurement_rules(rates[-1]),
        "pilot": {"session": session, "common_phase": phase, "initial_rates": initial_rates,
                  "rate_grid_rule": rate_grid_rule,
                  "common_evidence_sha256": sha(common_path), "evidence": evidence,
                  "selection_rule": "Choose the highest valid rate passing p95, failures and the pending proxy. Break ties by p95, mean memory, then replicas. Batch selection requires observed multi-image execution."},
    }


def validate(spec, explicit, live=True):
    if spec["protocol_version"] != 1 or spec["experiment"] != "resnet18-cpu-json-v1":
        raise ValueError("Unsupported frozen manifest version")
    datetime.fromisoformat(spec["created_utc"])
    expected_sections = {
        "environment": {"recorded_date", "host", "wsl", "docker"},
        "versions": {"fastapi", "uvicorn", "bentoml", "triton_release", "onnxruntime", "loadgen"},
        "images": {"fastapi", "triton", "bentoml", "loadgen"},
        "batch_semantics": {"triton", "bentoml"},
        "pilot": {"session", "common_phase", "initial_rates", "rate_grid_rule", "common_evidence_sha256", "evidence",
                  "selection_rule"},
    }
    for section, fields in expected_sections.items():
        if set(spec[section]) != fields or not all(spec[section].values()):
            raise ValueError(f"Unresolved manifest section: {section}")
    rates = spec["rates"]
    if len(rates) != 6 or rates != sorted(set(rates)) or rates[0] <= 0:
        raise ValueError("Expected six increasing positive rates")
    if spec["order_seed"] != ORDER_SEED or spec["repetitions"] != 3 or spec["order"] != trial_order(rates):
        raise ValueError("The trial matrix or order does not match the frozen protocol")
    if spec["rules"] != measurement_rules(rates[-1]) or set(spec["modes"]) != set(CONFIGURATIONS):
        raise ValueError("Missing or inconsistent settings or service modes")
    if set(spec["checksums"]) != set(INPUTS):
        raise ValueError("Required input hashes are missing")
    for relpath, digest in spec["checksums"].items():
        if input_sha(ROOT / relpath) != digest:
            raise ValueError(f"Artifact changed: {relpath}")
    model = spec["model"]
    if (model != read_json(ROOT / "artifacts/model/resnet18.json")
            or model["sha256"] != spec["checksums"]["artifacts/model/resnet18.onnx"] or model["opset"] != 17):
        raise ValueError("Wrong model metadata")
    resources = spec["resources"]
    if (resources["client_cpu"] not in (2, 3) or resources["service_cpu"] != 4
            or resources["client_memory_bytes"] != 1024**3 or resources["service_memory_bytes"] != 4 * 1024**3):
        raise ValueError("Unexpected resource budget")
    transport = spec["transport"]
    corpus = read_json(ROOT / "artifacts/corpus/correctness.json")
    body_sizes = transport["request_body_bytes_by_corpus_id"]
    response_sizes = transport["sampled_success_response_bytes"]
    if (transport["protocol"] != "HTTP/1.1" or transport["encoding"] != "JSON"
            or transport["request"]["shape"] != [1, 3, 224, 224] or transport["response"]["shape"] != [1, 1000]
            or set(transport["targets"]) != set(CONFIGURATIONS) or not all(transport["targets"].values())
            or set(body_sizes) != {"fastapi", "triton", "bentoml"}
            or set(response_sizes) != set(body_sizes)
            or any(not (0 < size["min"] <= size["max"] and size["samples"] > 0)
                   for size in response_sizes.values())
            or any(set(sizes) != set(corpus["image_ids"]) or any(size <= 0 for size in sizes.values())
                   for sizes in body_sizes.values())):
        raise ValueError("Missing or invalid HTTP transport settings")
    if spec["numerical_validation"] != {
        "rtol": corpus["rtol"], "atol": corpus["atol"], "items": len(corpus["image_ids"]),
    }:
        raise ValueError("Numerical settings differ from the prepared corpus")
    evidence = spec["pilot"]["evidence"]
    if set(evidence) != set(CONFIGURATIONS) or all(run["common_max_passed"] for run in evidence.values()):
        raise ValueError("Missing pilot evidence or observed overload")
    for name, runtime in spec["modes"].items():
        batched = name in ("triton_batch", "bentoml_batch")
        expected = describe_layout(name, runtime["layout"], runtime["max_batch_size"] if batched else None,
                                   runtime["batch_latency"])
        if runtime != expected:
            raise ValueError(f"Inconsistent runtime options: {name}")
        if batched and runtime["layout"] != spec["modes"][name.replace("_batch", "_no_batch")]["layout"]:
            raise ValueError(f"Batching must use the paired unbatched layout: {name}")
        if batched and not evidence[name]["native_batch_run_ids"]:
            raise ValueError(f"No observed native batching for {name}")
    if not live:
        return
    if output("git", "diff", spec["source_commit"], "--name-only", "--", *SOURCE):
        raise ValueError("Benchmark source differs from the measured Git revision")
    if output("git", "ls-files", "--others", "--exclude-standard", "--", *SOURCE):
        raise ValueError("Untracked files exist in benchmark source directories")
    details, docker = engine(explicit)
    recorded_engine = spec["engine"].copy()
    recorded_memory = recorded_engine.pop("MemTotal")
    current_memory = details.pop("MemTotal")
    # WSL's boot-time reserved pages can change while the configured VM budget stays fixed.
    if (details != recorded_engine or abs(current_memory - recorded_memory) > 16 * 1024**2
            or image_refs(docker) != spec["images"]):
        raise ValueError("Docker environment or images differ from the frozen settings")


def main(args):
    path = args.manifest
    checksum = path.with_suffix(".sha256")
    if args.command == "write":
        if path.exists() or checksum.exists():
            raise FileExistsError(f"Frozen output already exists: {path}")
        spec = build(args.session, args.docker, args.common_phase)
        validate(spec, args.docker)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(spec, stream, indent=2, allow_nan=False)
            stream.write("\n")
        with checksum.open("x", encoding="ascii", newline="\n") as stream:
            stream.write(f"{sha(path)}  {path.name}\n")
    expected = checksum.read_text(encoding="ascii").split()[0]
    if sha(path) != expected:
        raise ValueError(f"Manifest checksum changed: {path}")
    validate(read_json(path), args.docker)
    print(f"Verified {path} ({expected})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("write", "check"))
    parser.add_argument("--session", default="stage07-layout-v1")
    parser.add_argument("--common-phase", default="common")
    parser.add_argument("--manifest", type=Path, default=DEFAULT)
    parser.add_argument("--docker", type=Path)
    main(parser.parse_args())
