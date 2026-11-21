"""Measure sequential CPU inference in the frozen FastAPI image without HTTP."""

import argparse
import hashlib
import os
import platform
import random
import subprocess
import time
import uuid
from datetime import UTC, datetime
from itertools import cycle, islice
from pathlib import Path
from statistics import median

from benchmark.artifacts import read_json, read_jsonl, write_json, write_jsonl
from benchmark.summary import SECOND, latency_stats
from benchmark.telemetry import sample_resources

THREADS = (1, 2, 4)
WARMUPS = 100
CALLS = 1_000


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def measure(directory):
    import numpy as np
    import onnxruntime as ort

    from common.corpus import load_corpus
    from common.ort_model import MODEL_PATH, ResNet18

    trial = read_json(directory / "trial.json")
    if sha256(MODEL_PATH) != trial["model_sha256"]:
        raise ValueError("Mounted model does not match the frozen model")
    corpus, inputs, expected = load_corpus()
    if (corpus["inputs_sha256"], corpus["logits_sha256"]) != (trial["inputs_sha256"], trial["logits_sha256"]):
        raise ValueError("Mounted corpus does not match the frozen corpus")

    session = ResNet18().session
    options = session.get_session_options()
    providers = session.get_providers()
    if (ort.__version__ != trial["onnxruntime"] or providers != ["CPUExecutionProvider"]
            or options.intra_op_num_threads != trial["intra_op_threads"] or options.inter_op_num_threads != 1
            or options.execution_mode != ort.ExecutionMode.ORT_SEQUENTIAL
            or options.graph_optimization_level != ort.GraphOptimizationLevel.ORT_ENABLE_ALL):
        raise ValueError("Effective ONNX Runtime settings differ from the reference settings")

    image_ids = corpus["image_ids"]
    feeds = [{"input": inputs[i:i + 1]} for i in range(len(image_ids))]
    indices = list(range(len(image_ids)))
    random.Random(trial["seed"]).shuffle(indices)
    sequence = cycle(indices)
    output_names = ["logits"]

    def checked_result(i, logits):
        reference = expected[i:i + 1]
        if (logits.shape != reference.shape or logits.dtype != np.float32 or not np.isfinite(logits).all()
                or not np.allclose(logits, reference, rtol=corpus["rtol"], atol=corpus["atol"])):
            raise ValueError(f"Wrong logits for {image_ids[i]}")
        return float(np.max(np.abs(logits - reference)))

    before = sample_resources()
    quota, period = map(int, before["cpu_max"].split())
    if quota != period * trial["cpu"] or int(before["memory_max"]) != trial["memory_bytes"]:
        raise ValueError("Effective container resource limits differ from the frozen service budget")
    for i in islice(sequence, WARMUPS):
        checked_result(i, session.run(output_names, feeds[i])[0])

    rows = []
    write_json(directory / "runtime.json", {
        "started_utc": datetime.now(UTC).isoformat(), "monotonic_origin_ns": time.perf_counter_ns(),
        "provider": providers[0], "onnxruntime": ort.__version__, "numpy": np.__version__,
        "python": platform.python_version(), "kernel": platform.release(),
        "intra_op_threads": options.intra_op_num_threads, "inter_op_threads": options.inter_op_num_threads,
        "execution_mode": "sequential", "graph_optimization": "all", "spin_wait": "ORT defaults",
        "allowed_cpus": sorted(os.sched_getaffinity(0)), "resources_before_warmup": before,
        "warmups_verified": WARMUPS, "rtol": corpus["rtol"], "atol": corpus["atol"],
    })
    started = time.perf_counter_ns()
    try:
        for call, i in enumerate(islice(sequence, CALLS), start=1):
            feed = feeds[i]
            start = time.perf_counter_ns()
            outputs = session.run(output_names, feed)
            elapsed = time.perf_counter_ns() - start
            row = {"call": call, "corpus_id": image_ids[i], "duration_ns": elapsed, "max_abs_error": None}
            rows.append(row)
            row["max_abs_error"] = checked_result(i, outputs[0])
    finally:
        elapsed = time.perf_counter_ns() - started
        write_jsonl(directory / "calls.jsonl", rows)
        write_json(directory / "completion.json", {
            "timed_loop_wall_ns": elapsed, "resources_after_measurement": sample_resources(),
        })


def summarize_trial(directory):
    rows = read_jsonl(directory / "calls.jsonl")
    if len(rows) != CALLS or any(row["call"] != index or row["duration_ns"] <= 0 or row["max_abs_error"] is None
                                for index, row in enumerate(rows, start=1)):
        raise ValueError(f"Incomplete or invalid direct call records in {directory}")
    durations = [row["duration_ns"] for row in rows]
    return {"trial": directory.name, "calls": len(rows), **latency_stats(durations),
            "images_per_second": SECOND * len(rows) / sum(durations),
            "max_abs_error": max(row["max_abs_error"] for row in rows)}


def run(args):
    from scripts.freeze_experiment import DEFAULT, ROOT, RUN_SEEDS, docker_path, validate

    frozen = read_json(DEFAULT)
    frozen_hash = sha256(DEFAULT)
    if frozen_hash != DEFAULT.with_suffix(".sha256").read_text(encoding="ascii").split()[0]:
        raise ValueError("Frozen manifest checksum changed")
    validate(frozen, args.docker)
    docker = docker_path(args.docker)
    image = frozen["images"]["fastapi"]
    resources = frozen["resources"]
    cpu, memory = resources["service_cpu"], resources["service_memory_bytes"]
    created = datetime.now(UTC)
    run_id = created.strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:10]
    directory = ROOT / "results/direct" / run_id
    directory.mkdir(parents=True, exist_ok=False)
    source = Path(__file__).resolve()
    write_json(directory / "manifest.json", {
        "run_id": run_id, "configuration": "ort_direct", "experiment": frozen["experiment"],
        "created_utc": created.isoformat(), "frozen_manifest_sha256": frozen_hash,
        "git_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "script_sha256": sha256(source), "image": image, "engine": frozen["engine"], "network": "none",
        "cpu": cpu, "memory_bytes": memory, "intra_op_threads": THREADS, "seeds": RUN_SEEDS,
        "warmup_calls_per_trial": WARMUPS, "timed_calls_per_trial": CALLS, "batch_size": 1,
        "timing": "Monotonic nanoseconds around session.run. Throughput is calls divided by summed call durations.",
        "summary_aggregation": "Median of the per-repetition metrics for each thread setting.",
    })
    print(f"Direct reference result path: {directory}", flush=True)
    mounts = [
        (source, "/app/run_direct_reference.py"), (ROOT / "benchmark", "/app/benchmark"),
        (ROOT / "common/corpus.py", "/app/common/corpus.py"),
        (ROOT / "artifacts/model/resnet18.onnx", "/model/resnet18.onnx"),
        (ROOT / "artifacts/corpus", "/corpus"),
    ]
    checksums = frozen["checksums"]
    repetitions = {threads: [] for threads in THREADS}
    label = "org.serving-benchmark.ort-direct"
    for repetition, seed in enumerate(RUN_SEEDS, start=1):
        for threads in THREADS[repetition - 1:] + THREADS[:repetition - 1]:
            for active_filter in ("label=com.docker.compose.project=serving-benchmark", f"label={label}"):
                if subprocess.check_output([str(docker), "ps", "-q", "--filter", active_filter], cwd=ROOT).strip():
                    raise RuntimeError("Wait for the existing benchmark container to exit")
            trial = directory / f"t{threads}-r{repetition}"
            trial.mkdir()
            write_json(trial / "trial.json", {
                "run_id": run_id, "repetition": repetition, "seed": seed, "intra_op_threads": threads,
                "model_sha256": checksums["artifacts/model/resnet18.onnx"], "cpu": cpu, "memory_bytes": memory,
                "inputs_sha256": checksums["artifacts/corpus/inputs.npy"],
                "logits_sha256": checksums["artifacts/corpus/reference_logits.npy"],
                "onnxruntime": frozen["versions"]["onnxruntime"],
            })
            command = [str(docker), "run", "--rm", "--pull", "never", "--network", "none", "--label", label,
                       "--name", f"ort-direct-{run_id.lower()}-{trial.name}", "--cpus", str(cpu), "--memory", str(memory),
                       "--env", f"BENCH_ORT_THREADS={threads}", "--entrypoint", "python"]
            for host, target in mounts:
                command.extend(["--mount", f"type=bind,source={host},target={target},readonly"])
            command.extend(["--mount", f"type=bind,source={trial},target=/output", image["id"],
                            "/app/run_direct_reference.py", "--measure", "/output"])
            print(f"Measuring {trial.name}", flush=True)
            with (trial / "container.log").open("xb") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            write_json(trial / "runner_status.json", {"exit_code": result.returncode})
            result.check_returncode()
            summary = summarize_trial(trial)
            repetitions[threads].append(summary)
            write_json(trial / "summary.json", summary)
    write_json(directory / "summary.json", {
        "configuration": "ort_direct", "run_id": run_id, "threads": {
            threads: {
                **{metric: median(row[metric] for row in trials)
                   for metric in ("p50_ms", "p95_ms", "images_per_second")},
                "repetitions": trials,
            } for threads, trials in repetitions.items()
        },
    })
    print(f"Completed {sum(map(len, repetitions.values()))} trials: {directory / 'summary.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", type=Path)
    parser.add_argument("--measure", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.measure:
        measure(args.measure)
    else:
        run(args)
