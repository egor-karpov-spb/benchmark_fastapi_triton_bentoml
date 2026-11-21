"""Run one short HTTP trial against the frozen setup before the main series."""

import argparse
import shutil
import time
from pathlib import Path

from benchmark.artifacts import read_json, write_json
from common.configurations import CONFIGURATIONS
from scripts.freeze_experiment import DEFAULT, ROOT, engine, sha, validate
from scripts.run_probe import run

CONFIGURATION = "triton_batch"
DURATION_S = 15


def main(args):
    digest = sha(DEFAULT)
    if digest != DEFAULT.with_suffix(".sha256").read_text(encoding="ascii").split()[0]:
        raise ValueError("Frozen manifest checksum changed")
    frozen = read_json(DEFAULT)
    validate(frozen, args.docker)
    _, docker = engine(args.docker)
    if docker("ps", "-q", "--filter", "label=com.docker.compose.project=serving-benchmark") or docker(
        "ps", "-q", "--filter", "label=org.serving-benchmark.ort-direct"
    ):
        raise RuntimeError("Wait for the existing benchmark containers to exit")

    results = ROOT / "results"
    free_before = shutil.disk_usage(results).free
    runtime = frozen["modes"][CONFIGURATION]
    rules = frozen["rules"]
    rate = frozen["rates"][0]
    warmup = rules["timing"]["warmup_min_s"]
    experiment = f"{frozen['experiment']}-main-preflight"
    directory, summary, runner_errors = run(argparse.Namespace(
        configuration=CONFIGURATION, rate=rate, duration=DURATION_S, warmup=warmup,
        deadline=rules["workload"]["deadline_s"], in_flight=rules["workload"]["in_flight"],
        seed=frozen["order"][0]["seed"], repetition=1, experiment_id=experiment, kind="probe",
        latency_target=rules["slo"]["p95_success_ms"], client_cpus=frozen["resources"]["client_cpu"],
        expect_unavailable=False, docker=args.docker, layout=runtime["layout"],
        batch_size=runtime["max_batch_size"], batch_latency=runtime["batch_latency"],
    ))

    recovery_start = time.monotonic()
    errors = list(runner_errors) + summary["validity"]["reasons"] + summary["slo"]["reasons"]
    manifest = read_json(directory / "manifest.json")
    runner = read_json(directory / "runner_status.json")
    backend = CONFIGURATIONS[CONFIGURATION][1]
    if manifest["runtime"] != runtime or runner["manifest_sha256"] != sha(directory / "manifest.json"):
        errors.append("Run manifest or runtime settings differ from the verified configuration")
    if (runner["service_image"] != frozen["images"][backend]["id"]
            or manifest["loadgen_image"] != frozen["images"]["loadgen"]["id"]
            or runner["mounted_model_sha256"] != frozen["checksums"]["artifacts/model/resnet18.onnx"]):
        errors.append("Run image or model hashes differ from the frozen values")
    if (manifest["settings"]["validation_fraction"], manifest["settings"]["max_failure_fraction"]) != (
        rules["workload"]["validation_fraction"], rules["slo"]["max_failure_fraction"]
    ):
        errors.append("Run validation or failure threshold differs from the frozen values")
    if (runner["service_exit"] or {}).get("Status") != "exited" or docker(
        "ps", "-q", "--filter", "label=com.docker.compose.project=serving-benchmark"
    ):
        errors.append("Benchmark container exit was not verified")
    if docker("ps", "-aq", "--filter", f"name=^/benchmark-probe-{manifest['run_id'].lower()}$"):
        errors.append("The transient load generator container still exists")

    expected_arrivals = rate * DURATION_S
    completed = summary.get("outcomes", {}).get("success", 0)
    if (summary.get("scheduled"), summary.get("terminal_records"), completed) != (expected_arrivals,) * 3:
        errors.append("Expected one successful terminal record per planned arrival")
    if sum(int(size) * count for size, count in (summary.get("execution_batches") or {}).items()) != expected_arrivals:
        errors.append("Framework counters do not match the measured requests")
    if not summary.get("validation_checks") or not summary.get("queue", {}).get("client_pending_check_passed"):
        errors.append("Numeric validation or client pending-work check did not pass")
    measurement_path = directory / "measurement.json"
    if measurement_path.is_file():
        measurement = read_json(measurement_path)
        transport = measurement["transport"]
        if (measurement["target_url"] != frozen["transport"]["targets"][CONFIGURATION]
                or measurement["versions"] != frozen["versions"]["loadgen"]
                or transport["body_bytes_by_corpus_id"] != frozen["transport"]["request_body_bytes_by_corpus_id"][backend]
                or measurement["inputs_sha256"] != frozen["checksums"]["artifacts/corpus/inputs.npy"]
                or measurement["reference_sha256"] != frozen["checksums"]["artifacts/corpus/reference_logits.npy"]):
            errors.append("Observed transport, versions or corpus differ from the frozen setup")
        if measurement["warmup_outcomes"] != {"success": rate * warmup}:
            errors.append("Warmup did not successfully complete all planned arrivals")
    else:
        errors.append("Measurement metadata is missing")
    if sha(DEFAULT) != digest:
        errors.append("Frozen manifest changed during the preflight")

    time.sleep(max(0, rules["timing"]["recovery_min_s"] - (time.monotonic() - recovery_start)))
    write_json(directory / "preflight.json", {
        "passed": not errors, "errors": list(dict.fromkeys(errors)), "experiment_id": experiment,
        "frozen_manifest_sha256": digest, "recovery_after_stop_s": time.monotonic() - recovery_start,
        "result_files_bytes": sum(path.stat().st_size for path in directory.iterdir() if path.is_file()),
        "disk_free_bytes_before": free_before, "disk_free_bytes_after": shutil.disk_usage(results).free,
    })
    if errors:
        raise SystemExit(f"Preflight failed. See {directory / 'preflight.json'}")
    print(f"Verified frozen HTTP preflight: {directory / 'preflight.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docker", type=Path)
    main(parser.parse_args())
