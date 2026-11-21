import argparse
import json
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np

from common.configurations import TRITON_MODEL
from common.corpus import load_corpus
from common.http_contract import decode_logits, encode_inference, inference_path, readiness_path


def read_json(url, payload=None):
    if payload is None:
        request = Request(url)
    else:
        request = Request(url, payload, {"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        raw = response.read()
        return json.loads(raw) if raw else None


def wait_ready(url):
    deadline = time.monotonic() + 60
    last_error = None
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except (URLError, TimeoutError) as error:
            last_error = error
        time.sleep(1)
    raise RuntimeError(f"Readiness deadline exceeded at {url}") from last_error


def infer(url, service, payload):
    return decode_logits(service, read_json(url + inference_path(service), payload))


def triton_counts(url):
    stats = read_json(f"{url}{TRITON_MODEL}/stats")["model_stats"]
    record, = stats
    return int(record["inference_count"]), int(record["execution_count"])


def compare_logits(actual, expected, report, label):
    if actual.shape != (1, 1000) or not np.isfinite(actual).all():
        raise ValueError(f"{label} returned invalid logits with shape {actual.shape}")
    difference = float(np.max(np.abs(actual - expected)))
    if not np.allclose(actual, expected, rtol=report["rtol"], atol=report["atol"]):
        raise ValueError(f"{label} disagrees with the reference (max absolute error {difference})")
    return difference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("service", choices=("fastapi", "triton", "bentoml"))
    service = parser.parse_args().service
    url = f"http://{service}:8000"
    wait_ready(url + readiness_path(service))
    report, tensors, reference = load_corpus()

    config = None
    if service == "triton":
        config = read_json(f"{url}{TRITON_MODEL}/config")
        groups = config["instance_group"]
        if len(groups) != 1 or groups[0]["kind"] != "KIND_CPU" or groups[0]["count"] != 1:
            raise ValueError("Expected one Triton CPU instance")
        if config.get("max_batch_size", 0) != 0 or "dynamic_batching" in config:
            raise ValueError("Unexpected Triton batch configuration")
        counts = triton_counts(url)

    discrepancies = []
    for index in (0, 1, 0):
        actual = infer(url, service, encode_inference(service, tensors[index : index + 1]))
        discrepancies.append(compare_logits(actual, reference[index : index + 1], report, service))

    result = {
        "service": service,
        "ready": True,
        "requests": 3,
        "input_ids": [report["image_ids"][index] for index in (0, 1, 0)],
        "logits_shape": [1, 1000],
        "max_abs_error": max(discrepancies),
        "model_sha256_expected": report["model_sha256"],
    }
    if config is not None:
        after = triton_counts(url)
        count_delta = [end - start for start, end in zip(counts, after)]
        if count_delta != [3, 3]:
            raise ValueError(f"Expected three separate Triton executions, got {count_delta}")
        result["triton"] = {"config": config, "count_delta": count_delta, "server": read_json(f"{url}/v2")}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
